"""Gold set schema and helpers (loading, split sanity checks)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from rag.paths import GOLD

QuestionType = Literal["factual", "compound", "abstract", "negative"]
Split = Literal["val", "test"]

GOLD_PATH = GOLD / "gold.jsonl"
SPLIT_PATH = GOLD / "split.json"
REJECTED_PATH = GOLD / "rejected.jsonl"


class Evidence(BaseModel):
    doc_id: str
    title: str
    quote: str = Field(description="Verbatim fragment of the raw document supporting the answer")


class GoldItem(BaseModel):
    qid: str
    question: str
    type: QuestionType
    relevant_doc_ids: list[str]  # empty for negative questions
    evidence: list[Evidence]
    reference_answer: str  # for negatives: the expected "not found in the corpus" statement
    split: Split
    tags: list[str] = Field(default_factory=list)  # typo, colloquial, short, long, ...
    reviewed: bool = True


def load_gold(path: Path = GOLD_PATH) -> list[GoldItem]:
    with path.open(encoding="utf-8") as fh:
        return [GoldItem.model_validate_json(line) for line in fh if line.strip()]


def write_gold(items: list[GoldItem], path: Path = GOLD_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it.model_dump(), ensure_ascii=False) + "\n")


def by_split(items: list[GoldItem], split: Split) -> list[GoldItem]:
    return [it for it in items if it.split == split]


def qrels(items: list[GoldItem]) -> dict[str, set[str]]:
    return {it.qid: set(it.relevant_doc_ids) for it in items}


def qtypes(items: list[GoldItem]) -> dict[str, str]:
    return {it.qid: it.type for it in items}


def type_counts(items: list[GoldItem]) -> dict[str, int]:
    return dict(Counter(it.type for it in items))
