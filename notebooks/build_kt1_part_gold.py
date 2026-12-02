"""Cell definitions for the gold-set and baseline parts of notebooks/kt1.ipynb."""

GOLD_LOAD = '''\
from collections import Counter

from rag import goldgen
from rag.gold import GOLD_PATH, REJECTED_PATH, SPLIT_PATH, by_split, load_gold, type_counts

gold = load_gold()
cands = [json.loads(x) for name in ("candidates.jsonl", "candidates_compound_v2.jsonl")
         for x in (ROOT / "data/gold" / name).read_text().splitlines()]
review = json.loads((ROOT / "data/gold/review.json").read_text(encoding="utf-8"))
rejected = [json.loads(x) for x in REJECTED_PATH.read_text().splitlines()]

print("generation model:", goldgen.GEN_MODEL, "| temperature:", goldgen.GEN_TEMPERATURE,
      "| max_tokens:", goldgen.GEN_MAX_TOKENS, "| JSON mode, seed per candidate")
print("question styles:", list(goldgen.STYLES))
print("\\n--- system prompt ---\\n" + goldgen.SYSTEM)
for name in ("FACTUAL_PROMPT", "COMPOUND_PROMPT", "COMPOUND_V2_PROMPT", "ABSTRACT_PROMPT", "NEGATIVE_PROMPT"):
    print(f"\\n--- {name} ---\\n" + getattr(goldgen, name))
'''

GOLD_FUNNEL = '''\
rows = []
for t in ("factual", "compound", "abstract", "negative"):
    cs = [c for c in cands if c["type"] == t]
    auto_bad = [c for c in cs if c["parse_error"] or not c["question"]
                or (c["quotes"] and not all(c["quotes_verbatim"]))]
    manual_rej = [c for c in cs if review.get(c["cid"], {}).get("decision") == "reject"]
    rows.append({"type": t, "generated": len(cs), "auto-flagged (bad JSON / quote not verbatim)": len(auto_bad),
                 "rejected at manual review": len(manual_rej),
                 "final gold": sum(1 for g in gold if g.type == t)})
funnel = pd.DataFrame(rows).set_index("type")
funnel.loc["total"] = funnel.sum()
print(funnel.to_string())
print("\\nreviewed candidates:", len(review), "of", len(cands))
CLASSES = {
    "not self-contained / ambiguous entity": ("not self-contained", "ambiguous", "garbled"),
    "answer not supported by the document (hallucinated, speculative, vague)": (
        "hallucinat", "speculative", "vague", "not supported", "unsupported", "invents", "mismatch"),
    "quote not verbatim": ("not verbatim",),
    "nonsense / degenerate question": ("nonsense", "degenerate", "wrong", "false premise",
                                      "not compound", "arithmetic"),
    "answerable from the corpus (bad negative)": ("answerable", "can be inferred"),
    "valid but redundant (variety / quota)": ("near-identical", "over-representation"),
}
def reason_class(text):
    low = text.lower()
    for name, keys in CLASSES.items():
        if any(k in low for k in keys):
            return name
    return "other (inconsistent source, duplicate coverage, plan vs fact, ...)"
print("rejected at manual review by reason class:")
print(pd.Series([reason_class(r["reason"]) for r in review.values() if r["decision"] == "reject"])
      .value_counts().to_string())
'''

GOLD_REJECTED = '''\
shown, seen = [], set()
for r in rejected:
    key = r["reject_reason"].split(":")[0]
    if key in seen or r["reject_reason"].startswith("accepted by review"):
        continue
    seen.add(key)
    shown.append(r)
for r in shown[:6]:
    print(f"[{r['cid']}] ({r['type']}) {r['question']!r}")
    print("    docs:", r["titles"])
    if r["answer"]:
        print("    LLM answer:", r["answer"][:200])
    print("    REJECTED:", r["reject_reason"])
    print()
'''

GOLD_FINAL = '''\
split = json.loads(SPLIT_PATH.read_text())
val, test = by_split(gold, "val"), by_split(gold, "test")
assert not set(split["val"]) & set(split["test"]) and len(split["val"]) + len(split["test"]) == len(gold)
tbl = pd.DataFrame({"val": pd.Series(type_counts(val)), "test": pd.Series(type_counts(test))}).fillna(0).astype(int)
tbl["total"] = tbl.val + tbl.test
tbl["share, %"] = (tbl.total / tbl.total.sum() * 100).round(0).astype(int)
tbl.loc["total"] = [tbl.val.sum(), tbl.test.sum(), tbl.total.sum(), 100]
print(tbl.to_string())
print(f"\\nval share: {len(val) / len(gold):.0%}, test share: {len(test) / len(gold):.0%}; split frozen in data/gold/split.json (seed {split['seed']})")

tags = Counter(t for g in gold for t in g.tags if not t.startswith("original:"))
print("\\nstyle / bonus tags:", dict(tags))
print(f"questions with typos: {tags['typo']} ({tags['typo'] / len(gold):.0%})")
words = [len(g.question.split()) for g in gold]
print("question length in words: min", min(words), "median", int(np.median(words)), "max", max(words))
n_docs = Counter(len(g.relevant_doc_ids) for g in gold)
print("relevant docs per question:", dict(sorted(n_docs.items())))
print("distinct relevant docs:", len({d for g in gold for d in g.relevant_doc_ids}), "of", len(docs))
'''

GOLD_SAMPLES = '''\
for t in ("factual", "compound", "abstract", "negative"):
    for g in [x for x in gold if x.type == t][:2]:
        print(f"[{g.qid}] ({g.type}, {g.split}) {g.question}")
        print("    reference:", g.reference_answer[:240])
        for ev in g.evidence:
            print(f"    evidence <{ev.title}>: {ev.quote[:200]}")
        print("    tags:", [x for x in g.tags if not x.startswith("original:")])
    print()
'''

NEG_CHECK = '''\
neg = [g for g in gold if g.type == "negative"]
rows = []
for g in neg:
    r = review[g.qid]
    rows.append({"qid": g.qid, "question": g.question, "entity": r.get("entity", ""),
                 "grep_hits_in_corpus": r.get("entity_hits"), "check": r.get("notes", "")[:90]})
print(pd.DataFrame(rows).to_string(index=False))
'''

BASELINE = '''\
base = pd.DataFrame([json.loads(x) for x in (ROOT / "data/gold/baseline_no_rag_val.jsonl").read_text().splitlines()])
manual = json.loads((ROOT / "data/gold/baseline_manual_labels.json").read_text(encoding="utf-8"))
base["manual"] = base.qid.map(lambda q: manual[q]["verdict"])
print("val questions:", len(base), "| types:", base.type.value_counts().to_dict())

def summarize(col):
    out = {}
    for t, g in [("all", base), *base.groupby("type")]:
        ans = g[g.type != "negative"]
        out[t] = {
            "n": len(g),
            "correct": (g[col] == "correct").sum() if t != "negative" else np.nan,
            "partial": (g[col] == "partial").sum() if t != "negative" else np.nan,
            "incorrect": (g[col] == "incorrect").sum(),
            "abstain": (g[col] == "abstain").sum(),
        }
    return pd.DataFrame(out).T

print("\\n== verdicts by judge (same LLM, T=0) ==")
print(summarize("judge_verdict").to_string())
print("\\n== verdicts by manual check (reading every answer against the reference/evidence) ==")
print(summarize("manual").to_string())

ans_q = base[base.type != "negative"]
neg_q = base[base.type == "negative"]
res = {
    "accuracy_strict (correct)": (ans_q.manual == "correct").mean(),
    "accuracy_lenient (correct+partial)": ans_q.manual.isin(["correct", "partial"]).mean(),
    "hallucination_rate_on_answerable (incorrect)": (ans_q.manual == "incorrect").mean(),
    "abstain_rate_on_answerable": (ans_q.manual == "abstain").mean(),
    "negative: correctly says no answer": (neg_q.manual == "abstain").mean(),
    "negative: invents an answer": (neg_q.manual == "incorrect").mean(),
}
print()
print(pd.Series(res).round(3).to_string())
agree = (base.judge_verdict == base.manual).mean()
print(f"\\njudge vs manual exact agreement: {agree:.0%} ({(base.judge_verdict == base.manual).sum()}/{len(base)})")
print(pd.crosstab(base.judge_verdict, base.manual).to_string())
BASELINE_RES = res
'''

BASELINE_EXAMPLES = '''\
for t in ("factual", "compound", "abstract", "negative"):
    for _, r in base[base.type == t].head(2).iterrows():
        print(f"[{r.qid}] ({t}) Q: {r.question}")
        print(f"    reference: {r.reference[:160]}")
        print(f"    model:     {r.answer[:240]}")
        print(f"    judge={r.judge_verdict} manual={r.manual}")
    print()
'''

BASELINE_LOG = '''\
from rag.explog import read_log

log = read_log(ROOT / "logs" / "experiments.jsonl")
print(log[["ts", "kt", "name", "split", "tokens.prompt", "tokens.completion", "duration_s"]].to_string(index=False))
'''
