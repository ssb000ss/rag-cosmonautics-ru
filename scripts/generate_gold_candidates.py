"""Step 1 of gold creation: ask the LLM for candidate questions (to be reviewed by a human).

Writes data/gold/candidates.jsonl. All LLM calls are cached in data/cache/llm_cache.jsonl, so the
script is re-runnable. Config (model, temperature, prompts) lives in rag.goldgen.
"""

from __future__ import annotations

import json
import logging
import random
import re

from rag.corpus import Document, load_documents
from rag.goldgen import (
    ABSTRACT_PROMPT,
    COMPOUND_PROMPT,
    FACTUAL_PROMPT,
    GEN_MAX_TOKENS,
    GEN_TEMPERATURE,
    NEGATIVE_PROMPT,
    STYLES,
    SYSTEM,
    Parsed,
    llm_view,
    parse_json,
    quote_in_view,
    window,
)
from rag.llm import LLMClient
from rag.paths import GOLD, RAW

SEED = 42
N = {"factual": 30, "compound": 30, "abstract": 20, "negative": 24}
MIN_VIEW, MAX_VIEW = 2500, 40000
LINK_RE = re.compile(r"\[\[([^\]|#]+)")

log = logging.getLogger("gold_candidates")


def eligible(doc: Document, view: str) -> bool:
    return (
        doc.kind == "article"
        and not doc.title.startswith("Список")
        and MIN_VIEW <= len(view) <= MAX_VIEW
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = random.Random(SEED)
    docs = load_documents()
    views = {d.doc_id: llm_view(d.text) for d in docs}
    articles = {d.title: d for d in docs if d.kind == "article"}
    pool = sorted(
        (d for d in articles.values() if eligible(d, views[d.doc_id])), key=lambda d: d.title
    )
    log.info("eligible articles: %d", len(pool))
    style_names = list(STYLES)

    def style() -> str:
        return rng.choice(style_names)

    # pairs of linked articles for compound questions
    eligible_titles = {d.title for d in pool}
    pairs = []
    for d in pool:
        for t in sorted(set(LINK_RE.findall(d.text))):
            t = t.strip()
            if t in eligible_titles and t != d.title:
                pairs.append((d.title, t))
    rng.shuffle(pairs)
    chosen_pairs, used = [], set()
    for a, b in pairs:
        if a in used or b in used:
            continue
        used.update((a, b))
        chosen_pairs.append((a, b))
        if len(chosen_pairs) >= N["compound"]:
            break

    rest = [d for d in pool if d.title not in used]
    rng.shuffle(rest)
    factual_docs = rest[: N["factual"]]
    abstract_docs = rest[N["factual"] : N["factual"] + N["abstract"]]

    corpus_titles = set(articles)
    all_titles = json.loads((RAW / "titles.json").read_text(encoding="utf-8"))
    absent = sorted(
        t
        for t in all_titles
        if t not in corpus_titles and not t.startswith("Список") and not re.match(r"^\d{4}", t)
    )
    neg_titles = rng.sample(absent, N["negative"])

    llm = LLMClient()
    out = []

    def ask(prompt: str, seed: int):
        """One LLM call; on a server-side failure retry once with another seed, then give up."""
        for attempt_seed in (seed, seed + 1000):
            try:
                resp = llm.chat(
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                    temperature=GEN_TEMPERATURE,
                    max_tokens=GEN_MAX_TOKENS,
                    seed=attempt_seed,
                    json_mode=True,
                )
            except RuntimeError as exc:
                log.warning("LLM failed for seed %d: %s", attempt_seed, exc)
                continue
            return resp, parse_json(resp.text)
        return None, Parsed(None, "llm failed twice")

    def add(
        cid: str,
        qtype: str,
        docs_: list[Document],
        sty: str,
        parsed,
        quotes: list[str],
        views_: list[str],
    ) -> None:
        data = parsed.data or {}
        out.append(
            {
                "cid": cid,
                "type": qtype,
                "style": sty,
                "doc_ids": [d.doc_id for d in docs_],
                "titles": [d.title for d in docs_],
                "question": data.get("question", ""),
                "answer": data.get("answer", ""),
                "quotes": quotes,
                "quotes_verbatim": [
                    quote_in_view(q, v) for q, v in zip(quotes, views_, strict=False)
                ],
                "parse_error": parsed.error,
            }
        )

    for i, d in enumerate(factual_docs):
        sty = style()
        start = 0 if i % 2 == 0 else rng.randint(0, max(0, len(views[d.doc_id]) - 6000))
        text = window(views[d.doc_id], 5000, start)
        _, p = ask(FACTUAL_PROMPT.format(title=d.title, text=text, style=STYLES[sty]), 100 + i)
        q = (p.data or {}).get("quote", "")
        add(f"F{i:02d}", "factual", [d], sty, p, [q], [text])
        log.info("factual %d/%d %s", i + 1, len(factual_docs), d.title)

    for i, (ta, tb) in enumerate(chosen_pairs):
        da, db = articles[ta], articles[tb]
        sty = style()
        xa, xb = window(views[da.doc_id], 3000), window(views[db.doc_id], 3000)
        prompt = COMPOUND_PROMPT.format(
            title_a=ta, title_b=tb, text_a=xa, text_b=xb, style=STYLES[sty]
        )
        _, p = ask(prompt, 200 + i)
        d_ = p.data or {}
        add(
            f"C{i:02d}",
            "compound",
            [da, db],
            sty,
            p,
            [d_.get("quote_a", ""), d_.get("quote_b", "")],
            [xa, xb],
        )
        log.info("compound %d/%d %s + %s", i + 1, len(chosen_pairs), ta, tb)

    for i, d in enumerate(abstract_docs):
        sty = style()
        start = rng.randint(0, max(0, len(views[d.doc_id]) - 6000))
        text = window(views[d.doc_id], 6000, start)
        _, p = ask(ABSTRACT_PROMPT.format(title=d.title, text=text, style=STYLES[sty]), 300 + i)
        add(f"A{i:02d}", "abstract", [d], sty, p, [(p.data or {}).get("quote", "")], [text])
        log.info("abstract %d/%d %s", i + 1, len(abstract_docs), d.title)

    for i, t in enumerate(neg_titles):
        sty = style()
        _, p = ask(NEGATIVE_PROMPT.format(title=t, style=STYLES[sty]), 400 + i)
        out.append(
            {
                "cid": f"N{i:02d}",
                "type": "negative",
                "style": sty,
                "doc_ids": [],
                "titles": [t],
                "question": (p.data or {}).get("question", ""),
                "answer": "",
                "quotes": [],
                "quotes_verbatim": [],
                "parse_error": p.error,
            }
        )
        log.info("negative %d/%d %s", i + 1, len(neg_titles), t)

    GOLD.mkdir(parents=True, exist_ok=True)
    with (GOLD / "candidates.jsonl").open("w", encoding="utf-8") as fh:
        for rec in out:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log.info("saved %d candidates; llm usage %s", len(out), llm.usage)


if __name__ == "__main__":
    main()
