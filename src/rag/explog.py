"""Single JSONL log of all experiments (feeds the final report)."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from rag.paths import EXPERIMENT_LOG, ROOT


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def log_experiment(
    kt: str,
    name: str,
    split: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    *,
    latency_ms: float | None = None,
    tokens: dict[str, int] | None = None,
    duration_s: float | None = None,
    notes: str = "",
    path: Path = EXPERIMENT_LOG,
) -> dict[str, Any]:
    """Append one experiment record. ``split`` is "val", "test" or "all"."""
    if split not in {"val", "test", "all"}:
        raise ValueError(f"unknown split: {split}")
    record = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": _git_commit(),
        "kt": kt,
        "name": name,
        "split": split,
        "config": config,
        "metrics": metrics,
        "latency_ms": latency_ms,
        "tokens": tokens,
        "duration_s": duration_s,
        "notes": notes,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return record


def read_log(path: Path = EXPERIMENT_LOG) -> pd.DataFrame:
    """Load the log as a flat DataFrame (metrics.* and config.* columns)."""
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return pd.json_normalize(rows)
