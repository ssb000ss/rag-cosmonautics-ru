"""Step 3 of gold creation: assemble the final gold set from reviewed candidates.

Inputs : data/gold/candidates.jsonl (LLM output), data/gold/review.json (manual decisions).
Outputs: data/gold/gold.jsonl, data/gold/split.json (frozen val/test), data/gold/rejected.jsonl.

review.json: {cid: {"decision": "accept"|"reject", "reason": str, optional overrides:
"question", "answer", "quotes", "notes"}}. The split is stratified by question type and frozen
by this script with a fixed seed; do not re-run after experiments have started.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict

from rag.corpus import load_documents
from rag.gold import GOLD_PATH, REJECTED_PATH, SPLIT_PATH, Evidence, GoldItem, write_gold
from rag.goldgen import inject_typos
from rag.paths import GOLD

SEED = 42
QUOTA = {"factual": 15, "compound": 15, "abstract": 10, "negative": 10}
VAL_SHARE = 0.7
TYPO_SHARE = 0.16
NEGATIVE_ANSWER = "В корпусе ответа на этот вопрос нет."


def main() -> None:
    cands = []
    for name in ("candidates.jsonl", "candidates_compound_v2.jsonl"):
        cands += [json.loads(x) for x in (GOLD / name).read_text().splitlines()]
    review = json.loads((GOLD / "review.json").read_text(encoding="utf-8"))
    titles = {d.doc_id: d.title for d in load_documents()}
    rng = random.Random(SEED)

    accepted, rejected = [], []
    pool: dict[str, list] = defaultdict(list)
    for c in cands:
        r = review.get(c["cid"])
        if r is None:
            continue
        if r["decision"] == "reject":
            rejected.append({**c, "reject_reason": r["reason"]})
        else:
            pool[c["type"]].append((c, r))
    for qtype, lst in sorted(pool.items()):
        rng.shuffle(lst)  # seeded: the quota must not favour early candidates
        accepted += lst[: QUOTA[qtype]]
        rejected += [
            {**c, "reject_reason": "accepted by review but over the type quota"}
            for c, _ in lst[QUOTA[qtype] :]
        ]
    accepted.sort(key=lambda cr: cr[0]["cid"])

    items: list[GoldItem] = []
    for c, r in accepted:
        question = r.get("question", c["question"])
        answer = NEGATIVE_ANSWER if c["type"] == "negative" else r.get("answer", c["answer"])
        quotes = r.get("quotes", c["quotes"])
        evidence = [
            Evidence(doc_id=did, title=titles[did], quote=q)
            for did, q in zip(c["doc_ids"], quotes, strict=False)
        ]
        # abstract/factual have one doc and one quote; compound has two docs and two quotes
        tags = [f"style:{c['style']}", *r.get("tags", [])]
        items.append(
            GoldItem(
                qid=c["cid"],
                question=question,
                type=c["type"],
                relevant_doc_ids=list(c["doc_ids"]),
                evidence=evidence,
                reference_answer=answer,
                split="val",
                tags=tags,
            )
        )

    # typos in ~16% of questions (not on "short" ones, which would become unreadable)
    typo_pool = [it for it in items if "style:short" not in it.tags]
    for it in rng.sample(typo_pool, round(TYPO_SHARE * len(items))):
        noisy = inject_typos(it.question, rng)
        if noisy != it.question:
            it.tags.append("typo")
            it.tags.append(f"original:{it.question}")
            it.question = noisy

    # stratified split, frozen here
    by_type: dict[str, list[GoldItem]] = defaultdict(list)
    for it in items:
        by_type[it.type].append(it)
    for lst in by_type.values():
        rng.shuffle(lst)
        n_val = int(len(lst) * VAL_SHARE + 0.5)
        for j, it in enumerate(lst):
            it.split = "val" if j < n_val else "test"
    items.sort(key=lambda it: it.qid)

    write_gold(items, GOLD_PATH)
    split = {
        "seed": SEED,
        "val_share": VAL_SHARE,
        "val": [i.qid for i in items if i.split == "val"],
        "test": [i.qid for i in items if i.split == "test"],
    }
    SPLIT_PATH.write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
    with REJECTED_PATH.open("w", encoding="utf-8") as fh:
        for rec in rejected:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"gold: {len(items)} (val {len(split['val'])}, test {len(split['test'])}); "
        f"rejected: {len(rejected)}"
    )


if __name__ == "__main__":
    main()
