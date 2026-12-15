"""Tests for adjudicated failure audit annotations and Table S15b rendering."""
import sys
from pathlib import Path

import pandas as pd

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR / "analysis"))
import build_supplement_tables as bst  # noqa: E402


def test_adjudicated_annotations_clear_uncertain_queue():
    ann = pd.read_csv(MODULE_DIR / "analysis" / "failure_audit_annotations.csv")
    assert len(ann) == 160
    assert int(ann["uncertain"].astype(bool).sum()) == 0
    assert int(ann["formula_underspecified"].astype(bool).sum()) == 7

    queue = pd.read_csv(MODULE_DIR / "output" / "experiments" / "failure_audit" / "second_reader_queue.csv")
    assert len(queue) == 0


def test_category_counts_match_adjudicated_sample_and_s15_table():
    cat = pd.read_csv(MODULE_DIR / "output" / "experiments" / "failure_audit" / "category_counts.csv")
    nr = cat[cat["stratum"] == "needs_reading"].set_index(["family", "category"])

    assert int(nr.loc[("qwen", "wrong variables or units"), "count"]) == 45
    assert int(nr.loc[("qwen", "wrong branch"), "count"]) == 10
    assert int(nr.loc[("qwen", "wrong variables or units"), "formula_underspecified"]) == 0

    assert int(nr.loc[("qwen32b", "wrong variables or units"), "count"]) == 32
    assert int(nr.loc[("qwen32b", "wrong branch"), "count"]) == 24
    assert int(nr.loc[("qwen32b", "wrong variables or units"), "formula_underspecified"]) == 7
    assert int(cat["uncertain"].sum()) == 0

    tex = bst.s15(root=str(MODULE_DIR / "output" / "experiments" / "failure_audit"))
    assert "\\hspace{1em}Wrong variables or units & 45 & 32 \\\\" in tex
    assert "\\hspace{1em}Wrong branch & 10 & 24 \\\\" in tex
    assert "\\hspace{1em}\\emph{of which the supplied formula was underspecified} & 0 & 7 \\\\" in tex
    for label, cap in bst.captions_in(tex):
        assert bst.caption_words(cap) <= bst.MAX_CAPTION_WORDS, f"{label} exceeds word limit"
