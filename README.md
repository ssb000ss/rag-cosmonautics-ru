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
