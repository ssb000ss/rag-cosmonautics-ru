"""Download the raw corpus: Russian Wikipedia, topic "space exploration" (wikitext + talk pages).

Source is legal and login-free: MediaWiki API of ru.wikipedia.org (CC BY-SA 4.0).
We store raw wikitext (templates, infoboxes, <ref>, tables, categories) on purpose: this is the
"dirty" corpus the course requires. Talk pages ("Обсуждение:...") add forum-like noise.

Usage: python scripts/download_corpus.py [--max-articles 700] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from collections import deque

import httpx

from rag.corpus import Document, write_documents
from rag.paths import CORPUS_PATH

API = "https://ru.wikipedia.org/w/api.php"
UA = "gigaschool-rag-edu/0.1 (educational coursework project)"
ROOT_CATEGORIES = [
    "Ракеты-носители",
    "Космические аппараты",
    "Космодромы",
    "Орбитальные станции",
    "Космические программы",
    "Космонавтика России",
    "Космонавтика США",
    "Космонавтика СССР",
    "Пилотируемые космические аппараты",
    "Исследование Солнечной системы",
]
MAX_DEPTH = 1
BATCH = 20
PAUSE = 1.0
MIN_TALK_CHARS = 400

log = logging.getLogger("download_corpus")
logging.getLogger("httpx").setLevel(logging.WARNING)


def api_get(client: httpx.Client, **params: str | int) -> dict:
    params = {"format": "json", "formatversion": 2, **params}
    for attempt in range(8):
        resp = client.get(API, params=params)
        if resp.status_code == 200:
            time.sleep(PAUSE)
            return resp.json()
        wait = float(resp.headers.get("retry-after", 0)) or min(5 * 2**attempt, 90)
        log.warning("HTTP %s, retry in %ss", resp.status_code, wait)
        time.sleep(wait)
    resp.raise_for_status()
    raise RuntimeError("unreachable")


def category_members(client: httpx.Client, cat: str) -> tuple[list[str], list[str]]:
    pages: list[str] = []
    subcats: list[str] = []
    cont: dict = {}
    while True:
        data = api_get(
            client,
            action="query",
            list="categorymembers",
            cmtitle=f"Категория:{cat}",
            cmtype="page|subcat",
            cmlimit=500,
            **cont,
        )
        for m in data["query"]["categorymembers"]:
            if m["ns"] == 0:
                pages.append(m["title"])
            elif m["ns"] == 14:
                subcats.append(m["title"].removeprefix("Категория:"))
        if "continue" not in data:
            return pages, subcats
        cont = {"cmcontinue": data["continue"]["cmcontinue"]}


def collect_titles(client: httpx.Client) -> list[str]:
    cache_file = CORPUS_PATH.with_name("categories_cache.json")
    cache: dict[str, list[list[str]]] = (
        json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    )
    seen_cats: set[str] = set()
    titles: set[str] = set()
    queue: deque[tuple[str, int]] = deque((c, 0) for c in ROOT_CATEGORIES)
    while queue:
        cat, depth = queue.popleft()
        if cat in seen_cats:
            continue
        seen_cats.add(cat)
        if cat not in cache:
            cache[cat] = list(category_members(client, cat))
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        pages, subcats = cache[cat]
        titles.update(pages)
        log.info(
            "cat=%s depth=%d pages=%d subcats=%d total=%d",
            cat,
            depth,
            len(pages),
            len(subcats),
            len(titles),
        )
        if depth < MAX_DEPTH:
            queue.extend((s, depth + 1) for s in subcats)
    return sorted(titles)


def fetch_wikitext(client: httpx.Client, titles: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(titles), BATCH):
        chunk = titles[i : i + BATCH]
        data = api_get(
            client,
            action="query",
            prop="revisions",
            rvprop="content|ids|timestamp",
            rvslots="main",
            titles="|".join(chunk),
        )
        for page in data["query"]["pages"]:
            if page.get("missing") or "revisions" not in page:
                continue
            rev = page["revisions"][0]
            out[page["title"]] = {
                "revid": rev["revid"],
                "timestamp": rev["timestamp"],
                "text": rev["slots"]["main"]["content"],
            }
        if (i // BATCH) % 10 == 0:
            log.info("fetched %d/%d", min(i + BATCH, len(titles)), len(titles))
    return out


def is_redirect(text: str) -> bool:
    return text.lstrip().lower().startswith(("#redirect", "#перенаправление"))


def build_documents(articles: dict[str, dict], talks: dict[str, dict]) -> list[Document]:
    docs: list[Document] = []
    for kind, pages in (("article", articles), ("talk", talks)):
        for title in sorted(pages):
            meta = pages[title]
            if is_redirect(meta["text"]):
                continue
            if kind == "talk" and len(meta["text"]) < MIN_TALK_CHARS:
                continue
            url = f"https://ru.wikipedia.org/wiki/{title.replace(' ', '_')}"
            docs.append(
                Document(
                    doc_id=f"{kind}:{meta['revid']}",
                    kind=kind,
                    title=title,
                    url=url,
                    revid=meta["revid"],
                    timestamp=meta["timestamp"],
                    text=meta["text"],
                )
            )
    return docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-articles", type=int, default=700)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with httpx.Client(headers={"User-Agent": UA}, timeout=60) as client:
        titles_file = CORPUS_PATH.with_name("titles.json")
        if titles_file.exists():
            titles = json.loads(titles_file.read_text(encoding="utf-8"))
        else:
            titles = collect_titles(client)
            titles_file.parent.mkdir(parents=True, exist_ok=True)
            titles_file.write_text(json.dumps(titles, ensure_ascii=False), encoding="utf-8")
        log.info("candidate articles: %d", len(titles))
        rng = random.Random(args.seed)
        if len(titles) > args.max_articles:
            titles = sorted(rng.sample(titles, args.max_articles))
        articles = fetch_wikitext(client, titles)
        talks = fetch_wikitext(client, [f"Обсуждение:{t}" for t in titles])
    docs = build_documents(articles, talks)
    n = write_documents(docs)
    log.info("saved %d documents to %s", n, CORPUS_PATH)


if __name__ == "__main__":
    main()
