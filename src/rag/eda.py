"""EDA helpers for the raw (dirty) wikitext corpus. Nothing here modifies the corpus."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from datasketch import MinHash, MinHashLSH

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\U00002B00-\U00002BFF"
    "\U0000FE0F\U0000200D]"
)
NUMBER_RE = re.compile(r"^[\d\W]*\d[\d\W]*$")
MARKUP_RE = re.compile(r"\{\{|\}\}|\[\[|\]\]|<[^>]+>|^={2,}|={2,}$|^\||\|$|^'{2,}|'{2,}$|^#|^\*|^:")
WORD_RE = re.compile(r"^[^\W\d_]+(?:[-’'][^\W\d_]+)*[.,;:!?»)\]]*$|^[«(\[]?[^\W\d_]+")
TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
REF_RE = re.compile(r"<ref[^>]*?/>|<ref[^>]*>.*?</ref>", re.S)
TAG_RE = re.compile(r"<[^>]+>")
LINK_RE = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)

NOISE_CATEGORIES = ("url", "emoji", "number", "markup", "other_special")


def classify_token(tok: str) -> str:
    """Classify a whitespace token into url/emoji/number/markup/other_special/word."""
    if URL_RE.search(tok):
        return "url"
    if EMOJI_RE.search(tok):
        return "emoji"
    if MARKUP_RE.search(tok):
        return "markup"
    if NUMBER_RE.match(tok):
        return "number"
    if WORD_RE.match(tok):
        return "word"
    return "other_special"


def noise_profile(text: str) -> Counter:
    """Counts of whitespace tokens per category for one document."""
    return Counter(classify_token(t) for t in text.split())


def markup_char_share(text: str) -> float:
    """Share of characters inside templates, <ref> blocks, comments and HTML tags."""
    if not text:
        return 0.0
    covered = 0
    for rx in (COMMENT_RE, REF_RE, TEMPLATE_RE, TAG_RE):
        covered += sum(len(m.group(0)) for m in rx.finditer(text))
    return min(covered / len(text), 1.0)


def rough_plain_text(text: str) -> str:
    """Crude wikitext -> plain text, ONLY for EDA embeddings/clustering (not corpus cleaning)."""
    text = COMMENT_RE.sub(" ", text)
    text = REF_RE.sub(" ", text)
    for _ in range(4):  # nested templates
        text = TEMPLATE_RE.sub(" ", text)
    text = LINK_RE.sub(r"\1", text)
    text = TAG_RE.sub(" ", text)
    text = re.sub(r"[=*#:|'{}\[\]]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _shingles(text: str, n: int = 5) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def minhash(text: str, num_perm: int = 128, n: int = 5) -> MinHash:
    mh = MinHash(num_perm=num_perm, seed=1)
    for sh in _shingles(text, n):
        mh.update(sh.encode("utf-8"))
    return mh


@dataclass
class DuplicateReport:
    exact_groups: list[list[int]]
    near_pairs: list[tuple[int, int, float]]
    near_groups: list[list[int]]


def find_duplicates(
    texts: Sequence[str], threshold: float = 0.8, num_perm: int = 128
) -> DuplicateReport:
    """Exact duplicates (by text) and near-duplicates (MinHash LSH, Jaccard >= threshold).

    Only reports; the corpus is not modified.
    """
    by_text: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        by_text.setdefault(t, []).append(i)
    exact = [idxs for idxs in by_text.values() if len(idxs) > 1]

    hashes = [minhash(t, num_perm) for t in texts]
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for i, h in enumerate(hashes):
        lsh.insert(str(i), h)
    pairs: list[tuple[int, int, float]] = []
    for i, h in enumerate(hashes):
        for j_str in lsh.query(h):
            j = int(j_str)
            if j > i:
                pairs.append((i, j, h.jaccard(hashes[j])))

    parent = list(range(len(texts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in pairs:
        parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i, j, _ in pairs:
        for x in (i, j):
            groups.setdefault(find(x), [])
    members: dict[int, set[int]] = {r: set() for r in groups}
    for i, j, _ in pairs:
        members[find(i)].update((i, j))
    return DuplicateReport(exact, pairs, [sorted(v) for v in members.values()])


def top_terms_per_cluster(
    texts: Sequence[str], labels: Sequence[int], n_terms: int = 8
) -> dict[int, list[str]]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(max_df=0.5, min_df=3, token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
    x = vec.fit_transform(texts)
    vocab = np.array(vec.get_feature_names_out())
    labels_arr = np.asarray(labels)
    out: dict[int, list[str]] = {}
    for c in sorted(set(labels_arr.tolist())):
        centroid = np.asarray(x[labels_arr == c].mean(axis=0)).ravel()
        out[c] = vocab[np.argsort(centroid)[::-1][:n_terms]].tolist()
    return out
