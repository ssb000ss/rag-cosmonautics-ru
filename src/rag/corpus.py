"""Corpus loading: raw documents are kept as-is (dirty wikitext), no cleaning here."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from pydantic import BaseModel

from rag.paths import CORPUS_PATH


class Document(BaseModel):
    """One raw corpus document (a MediaWiki page in wikitext)."""

    doc_id: str
    kind: str  # "article" | "talk"
    title: str
    url: str
    revid: int
    timestamp: str
    text: str


def iter_documents(path: Path = CORPUS_PATH) -> Iterator[Document]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield Document.model_validate_json(line)


def load_documents(path: Path = CORPUS_PATH) -> list[Document]:
    return list(iter_documents(path))


def write_documents(docs: Iterable[Document], path: Path = CORPUS_PATH) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as fh:
        for doc in docs:
            fh.write(json.dumps(doc.model_dump(), ensure_ascii=False) + "\n")
            n += 1
    return n
