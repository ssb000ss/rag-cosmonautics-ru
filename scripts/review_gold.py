"""Print candidates for manual review with automatic sanity checks.

For each candidate: question, LLM answer, quotes with verbatim flag, and the top TF-IDF neighbours
of the question in the corpus (to spot ambiguous questions where another document answers too).
Usage: python scripts/review_gold.py [first_index] [last_index]
"""

from __future__ import annotations

import json
import sys

from sklearn.feature_extraction.text import TfidfVectorizer

from rag.corpus import load_documents
from rag.goldgen import llm_view
from rag.paths import GOLD


def main() -> None:
    lo = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    cands = [json.loads(x) for x in (GOLD / "candidates.jsonl").read_text().splitlines()]
    docs = load_documents()
    views = [llm_view(d.text) for d in docs]
    vec = TfidfVectorizer(sublinear_tf=True, token_pattern=r"(?u)\b\w{2,}\b", max_features=300000)
    mat = vec.fit_transform(views)
    for i, c in enumerate(cands):
        if not lo <= i <= hi:
            continue
        q = vec.transform([c["question"]])
        sims = (mat @ q.T).toarray().ravel()
        top = sims.argsort()[::-1][:3]
        print(f"=== [{i}] {c['cid']} type={c['type']} style={c['style']} docs={c['titles']}")
        print("Q:", c["question"])
        if c["answer"]:
            print("A:", c["answer"])
        for qt, ok in zip(c["quotes"], c["quotes_verbatim"], strict=False):
            print(f"   quote(verbatim={ok}):", qt[:300])
        if c["parse_error"]:
            print("   PARSE ERROR", c["parse_error"])
        print("   tfidf top3:", [(docs[j].title, round(float(sims[j]), 2)) for j in top])


if __name__ == "__main__":
    main()
