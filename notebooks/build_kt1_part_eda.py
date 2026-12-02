"""Cell definitions for the EDA part of notebooks/kt1.ipynb (assembled by build_kt1.py)."""

SETUP = '''\
# Colab: uncomment, clone the repo, then run from its root
# !git clone <repo-url> rag_project && %cd rag_project
# !pip install -q httpx openai pydantic pyyaml numpy pandas matplotlib scikit-learn datasketch \\
#     transformers sentence-transformers tqdm

import json
import logging
import sys
from pathlib import Path

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.getLogger("httpx").setLevel(logging.WARNING)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 110)
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
print("kernel python:", sys.executable)
'''

LOAD = '''\
from rag.corpus import load_documents
from rag.tokens import TOKENIZER_NAME, count_tokens

docs = load_documents()
cache = ROOT / "data" / "cache" / "doc_tokens.json"
if cache.exists() and json.loads(cache.read_text())["n"] == len(docs):
    n_tok = json.loads(cache.read_text())["tokens"]
else:
    n_tok = count_tokens([d.text for d in docs])
    cache.write_text(json.dumps({"n": len(docs), "tokens": n_tok}))

df = pd.DataFrame({
    "doc_id": [d.doc_id for d in docs], "kind": [d.kind for d in docs],
    "title": [d.title for d in docs], "tokens": n_tok, "chars": [len(d.text) for d in docs],
})
print(f"tokenizer: {TOKENIZER_NAME}")
print(f"documents: {len(df)}  tokens: {df.tokens.sum():,}  chars: {df.chars.sum():,}")
print(df.groupby("kind").agg(docs=("tokens", "size"), tokens=("tokens", "sum"),
                             median=("tokens", "median")).to_string())
'''

LENGTHS = '''\
q = df.tokens.quantile([0, .05, .25, .5, .75, .95, 1]).round(0).astype(int)
print("quantiles of document length in tokens:\\n", q.to_string())
print(f"mean={df.tokens.mean():.0f} std={df.tokens.std():.0f}")
short, long_ = (df.tokens < 50).sum(), (df.tokens > 2000).sum()
print(f"shorter than 50 tokens: {short}; longer than 2000 tokens: {long_} "
      f"({long_ / len(df):.1%} of docs, {df[df.tokens > 2000].tokens.sum() / df.tokens.sum():.1%} of tokens)")
print("longer than 10000 tokens:", (df.tokens > 10000).sum(), "; max:", df.tokens.max())
print("top-5 longest:", df.nlargest(5, "tokens")[["title", "tokens"]].values.tolist())
print("top-5 shortest:", df.nsmallest(5, "tokens")[["title", "tokens", "kind"]].values.tolist())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
bins = np.logspace(np.log10(df.tokens.min()), np.log10(df.tokens.max()), 40)
for kind, g in df.groupby("kind"):
    axes[0].hist(g.tokens, bins=bins, alpha=.7, label=kind)
axes[0].set_xscale("log")
axes[0].axvline(50, color="r", ls="--", label="50")
axes[0].axvline(2000, color="k", ls="--", label="2000")
axes[0].set(xlabel="tokens (log scale)", ylabel="documents", title="Document length")
axes[0].legend()
axes[1].boxplot([df[df.kind == k].tokens for k in ("article", "talk")], tick_labels=["article", "talk"])
axes[1].set_yscale("log")
axes[1].set(ylabel="tokens (log)", title="Boxplot by kind")
plt.tight_layout()
plt.savefig(FIG / "kt1_lengths.png", dpi=120)
plt.show()
'''

NOISE = '''\
from collections import Counter

from rag.eda import NOISE_CATEGORIES, markup_char_share, noise_profile

profiles = [noise_profile(d.text) for d in docs]
total = Counter()
for p in profiles:
    total += p
n_all = sum(total.values())
rows = {c: total[c] / n_all for c in [*NOISE_CATEGORIES, "word"]}
print(f"whitespace tokens in corpus: {n_all:,}")
print(pd.Series(rows).map("{:.1%}".format).to_string())

df["markup_char_share"] = [markup_char_share(d.text) for d in docs]
df["noise_share"] = [1 - p["word"] / max(sum(p.values()), 1) for p in profiles]
print("\\nshare of chars inside templates/<ref>/comments/tags: "
      f"mean {df.markup_char_share.mean():.1%}, median {df.markup_char_share.median():.1%}")
print(df.groupby("kind")[["markup_char_share", "noise_share"]].mean().round(3).to_string())
print("\\nnon-word token share per document: ", df.noise_share.describe().round(3).to_dict())

import re
from rag.eda import EMOJI_RE, URL_RE
print("\\nemoji chars in corpus:", sum(len(EMOJI_RE.findall(d.text)) for d in docs),
      "| URLs:", sum(len(URL_RE.findall(d.text)) for d in docs),
      "| <ref> tags:", sum(len(re.findall(r"<ref", d.text)) for d in docs),
      "| templates {{:", sum(d.text.count("{{") for d in docs),
      "| wikilinks [[:", sum(d.text.count("[[") for d in docs))

fig, ax = plt.subplots(figsize=(7, 3.5))
pd.Series(rows).sort_values().plot.barh(ax=ax)
ax.set(xlabel="share of whitespace tokens", title="Token categories (raw wikitext)")
plt.tight_layout()
plt.savefig(FIG / "kt1_noise.png", dpi=120)
plt.show()
'''

DUPS = '''\
from rag.eda import find_duplicates

texts = [d.text for d in docs]
rep08 = find_duplicates(texts, threshold=0.8)
rep05 = find_duplicates(texts, threshold=0.5)
titles = df.title.tolist()
print(f"exact duplicate groups: {len(rep08.exact_groups)}")
print(f"near-duplicate pairs (MinHash 128 perms, 5-word shingles) Jaccard>=0.8: {len(rep08.near_pairs)}, "
      f"groups: {len(rep08.near_groups)}, docs involved: {len({i for g in rep08.near_groups for i in g})}")
print(f"Jaccard>=0.5: pairs: {len(rep05.near_pairs)}, groups: {len(rep05.near_groups)}, "
      f"docs involved: {len({i for g in rep05.near_groups for i in g})} "
      f"({len({i for g in rep05.near_groups for i in g}) / len(docs):.1%} of corpus)")
for g in rep05.near_groups:
    print("  group:", [titles[i] for i in g][:6], "..." if len(g) > 6 else "")
print("\\nNothing is removed here: duplicates are only recorded (cleaning is KT 2).")
'''

CLUSTERS = '''\
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from rag.eda import rough_plain_text, top_terms_per_cluster

emb_cache = ROOT / "data" / "cache" / "eda_embeddings.npy"
plain = [rough_plain_text(d.text)[:1500] for d in docs]
if emb_cache.exists():
    emb = np.load(emb_cache)
else:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("cointegrated/rubert-tiny2", device="cpu")
    emb = model.encode(plain, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    np.save(emb_cache, emb)
print("embeddings:", emb.shape)

scores = {k: silhouette_score(emb, KMeans(k, n_init=10, random_state=SEED).fit_predict(emb))
          for k in range(4, 13)}
print("silhouette by k:", {k: round(v, 3) for k, v in scores.items()})
K = 8
labels = KMeans(K, n_init=10, random_state=SEED).fit_predict(emb)
df["cluster"] = labels
terms = top_terms_per_cluster(plain, labels, 8)
summary = df.groupby("cluster").agg(docs=("tokens", "size"), talk=("kind", lambda s: (s == "talk").sum()),
                                    median_tokens=("tokens", "median"))
summary["top_terms"] = [", ".join(terms[c]) for c in summary.index]
summary["examples"] = [" | ".join(df[(df.cluster == c) & (df.kind == "article")].title.head(3)) for c in summary.index]
print(summary.to_string())

xy = TSNE(2, random_state=SEED, perplexity=30, init="pca").fit_transform(emb)
fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="tab10", s=10)
ax.set(title=f"t-SNE of rubert-tiny2 embeddings, KMeans k={K}")
ax.legend(*sc.legend_elements(), title="cluster", loc="best", fontsize=7)
plt.tight_layout()
plt.savefig(FIG / "kt1_clusters.png", dpi=120)
plt.show()
'''
