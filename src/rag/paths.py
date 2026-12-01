"""Central place for repository paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
GOLD = DATA / "gold"
CACHE = DATA / "cache"
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"
CORPUS_PATH = RAW / "corpus.jsonl.gz"
EXPERIMENT_LOG = LOGS / "experiments.jsonl"
