"""Compound candidates, prompt v2 (after v1 yielded only a handful of usable questions).

v1 asked for "any question needing both fragments" and the 7B model produced vague or unrelated
questions. v2 pairs linked articles that share numeric infobox parameters and asks for a comparison
of one shared parameter. Output: data/gold/candidates_compound_v2.jsonl (reviewed by hand as well).
"""

from __future__ import annotations

import json
import logging
import random
import re

from rag.corpus import load_documents
from rag.goldgen import (
    COMPOUND_V2_PROMPT,
    GEN_MAX_TOKENS,
    STYLES,
    SYSTEM,
    Parsed,
    infobox_params,
    llm_view,
    parse_json,
    quote_in_view,
)
from rag.llm import LLMClient
from rag.paths import GOLD

SEED = 43
N_PAIRS = 40
TEMPERATURE = 0.4
LINK_RE = re.compile(r"\[\[([^\]|#]+)")
log = logging.getLogger("compound_v2")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    rng = random.Random(SEED)
    docs = [d for d in load_documents() if d.kind == "article"]
    by_title = {d.title: d for d in docs}
    params = {d.title: infobox_params(llm_view(d.text)) for d in docs}
    v1 = {
        json.loads(x)["titles"][i]
        for x in (GOLD / "candidates.jsonl").read_text().splitlines()
        if json.loads(x)["type"] == "compound"
        for i in (0, 1)
    }

    pairs = []
    for d in docs:
        if d.title in v1 or len(params[d.title]) < 3:
            continue
        for t in sorted(set(LINK_RE.findall(d.text))):
            t = t.strip()
            if t in by_title and t != d.title and t not in v1 and len(params.get(t, {})) >= 3:
                shared = sorted(set(params[d.title]) & set(params[t]))
                shared = [k for k in shared if k not in {"название", "имя", "страна"}]
                if len(shared) >= 2:
                    pairs.append((d.title, t, shared))
    rng.shuffle(pairs)
    chosen, used = [], set()
    for a, b, shared in pairs:
        if a in used or b in used:
            continue
        used.update((a, b))
        chosen.append((a, b, shared))
        if len(chosen) >= N_PAIRS:
            break
    log.info("pairs available: %d, chosen: %d", len(pairs), len(chosen))

    llm = LLMClient()
    out = []
    for i, (ta, tb, shared) in enumerate(chosen):
        da, db = by_title[ta], by_title[tb]
        va, vb = llm_view(da.text), llm_view(db.text)
        xa, xb = va[:2500], vb[:2500]
        sty = rng.choice(list(STYLES))
        prompt = COMPOUND_V2_PROMPT.format(
            title_a=ta,
            title_b=tb,
            text_a=xa,
            text_b=xb,
            shared=", ".join(shared[:8]),
            style=STYLES[sty],
        )
        parsed = Parsed(None, "llm failed twice")
        for seed in (500 + i, 1500 + i):
            try:
                resp = llm.chat(
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                    temperature=TEMPERATURE,
                    max_tokens=GEN_MAX_TOKENS,
                    seed=seed,
                    json_mode=True,
                )
            except RuntimeError as exc:
                log.warning("failed: %s", exc)
                continue
            parsed = parse_json(resp.text)
            break
        d_ = parsed.data or {}
        quotes = [d_.get("quote_a", ""), d_.get("quote_b", "")]
        out.append(
            {
                "cid": f"K{i:02d}",
                "type": "compound",
                "style": sty,
                "doc_ids": [da.doc_id, db.doc_id],
                "titles": [ta, tb],
                "question": d_.get("question", ""),
                "answer": d_.get("answer", ""),
                "quotes": quotes,
                "quotes_verbatim": [
                    quote_in_view(q, v) for q, v in zip(quotes, (va, vb), strict=True)
                ],
                "parse_error": parsed.error,
            }
        )
        log.info("v2 %d/%d %s + %s", i + 1, len(chosen), ta, tb)
    with (GOLD / "candidates_compound_v2.jsonl").open("w", encoding="utf-8") as fh:
        for rec in out:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log.info("saved %d; usage %s", len(out), llm.usage)


if __name__ == "__main__":
    main()
