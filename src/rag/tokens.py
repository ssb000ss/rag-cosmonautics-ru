"""Token counting with the tokenizer of the embedding model used later (BAAI/bge-m3, XLM-R)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

TOKENIZER_NAME = "BAAI/bge-m3"


@lru_cache(maxsize=1)
def get_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def count_tokens(texts: Sequence[str]) -> list[int]:
    """Number of tokens per text (special tokens excluded, no truncation)."""
    tok = get_tokenizer()
    enc = tok(list(texts), add_special_tokens=False, truncation=False)
    return [len(ids) for ids in enc["input_ids"]]
