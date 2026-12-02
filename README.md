# RAG project: space exploration (ru.wikipedia, raw wikitext)

End-to-end RAG project for the GigaSchool course "LLM-инженер, 4 поток". One corpus and one gold set
for checkpoints KT 1..KT 5; each checkpoint lives in its own branch (`kt1`..`kt5`) and goes into
`main` through a PR.

## Layout
- `src/rag/` - shared code: `corpus.py`, `tokens.py`, `eda.py`, `gold.py`, `metrics.py`
  (Hit/Recall/Precision/NDCG/MAP/MRR + breakdown by question type), `llm.py` (Ollama client with
  prompt-hash cache), `explog.py` (single JSONL experiment log).
- `scripts/` - reproducible pipelines (corpus download, gold generation, baseline).
- `data/raw/` - corpus (`corpus.jsonl.gz`), `data/gold/` - gold set and split, `data/cache/` - LLM cache.
- `logs/experiments.jsonl` - every experiment of every KT (config, split, metrics, latency, tokens).
- `notebooks/ktN.ipynb`, `reports/ktN.md` - checkpoint reports.
- `tests/` - pytest.

## Setup
```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -q
```
LLM: local Ollama (`ollama pull qwen2.5:7b-instruct`, endpoint `http://localhost:11434/v1`).

## KT 1 (branch `kt1`)
Corpus: 870 ru.wikipedia documents on space exploration (raw wikitext), 3.9M bge-m3 tokens.
Gold: 50 questions (15 factual / 15 compound / 10 abstract / 10 negative), frozen split val 36 / test 14.
Baseline without RAG on val: see `reports/kt1.md` and `notebooks/kt1.ipynb`.

Reproduce: `python scripts/download_corpus.py`, `scripts/generate_gold_candidates.py`,
`scripts/generate_gold_compound_v2.py`, manual review (`data/gold/review.json`), `scripts/build_gold.py`
(do not re-run after experiments start: the split is frozen), `scripts/run_baseline_no_rag.py`.
Notebook kernel: `python -m ipykernel install --sys-prefix --name rag_project`.
