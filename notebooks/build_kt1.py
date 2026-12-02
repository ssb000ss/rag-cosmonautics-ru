"""Assemble notebooks/kt1.ipynb from cell definitions (code cells + hand-written markdown).

Run: python notebooks/build_kt1.py && jupyter nbconvert --to notebook --execute --inplace ...
Markdown with numbers lives in notebooks/kt1_text.py and is checked against executed outputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).parent))
import build_kt1_part_eda as eda  # noqa: E402
import build_kt1_part_gold as gold  # noqa: E402
from kt1_text import TEXT  # noqa: E402


def md(key: str):
    return nbf.v4.new_markdown_cell(TEXT[key])


def code(src: str):
    return nbf.v4.new_code_cell(src)


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "rag_project", "display_name": "rag_project",
                                 "language": "python"}
    nb.cells = [
        md("title"), code(eda.SETUP),
        md("corpus_source"), code(eda.LOAD), md("corpus_note"),
        md("eda_intro"),
        md("eda_len"), code(eda.LENGTHS), md("eda_len_out"),
        md("eda_noise"), code(eda.NOISE), md("eda_noise_out"),
        md("eda_dups"), code(eda.DUPS), md("eda_dups_out"),
        md("eda_clusters"), code(eda.CLUSTERS), md("eda_clusters_out"),
        md("eda_conclusions"),
        md("gold_intro"), code(gold.GOLD_LOAD),
        md("gold_process"), code(gold.GOLD_FUNNEL), md("gold_funnel_out"),
        md("gold_rejected"), code(gold.GOLD_REJECTED),
        md("gold_neg"), code(gold.NEG_CHECK),
        md("gold_final"), code(gold.GOLD_FINAL), code(gold.GOLD_SAMPLES), md("gold_coverage"),
        md("baseline_intro"), code(gold.BASELINE), code(gold.BASELINE_EXAMPLES),
        code(gold.BASELINE_LOG), md("baseline_out"),
        md("criteria"),
    ]
    return nb


if __name__ == "__main__":
    out = Path(__file__).parent / "kt1.ipynb"
    nbf.write(build(), out)
    print("written", out)
