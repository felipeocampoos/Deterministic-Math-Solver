from pathlib import Path

import pandas as pd
import pytest

import adapters.counterfactual_adapter as m


def test_find_once_digit_boundaries():
    note = "weight 48 kg, 148 lb on file, creatinine 1.48"
    assert m.find_once(note, "48").group(0) == "48"
    assert m.find_once("pulse 80, BP 120/80", "80") is None  # twice


def test_pick_edit_skips_age_and_ambiguous_spellings():
    note = "A 70 year old, weight 70.5 kg, sodium 140 and 140 again, chloride 101."
    ents = {"age": [70, "years"], "Sodium": [140.0, "mEq/L"], "weight": [70.5, "kg"], "Chloride": [101.0, "mEq/L"]}
    key, num, lit, _ = m.pick_edit(note, ents)
    assert key == "weight" and lit == "70.5"


def test_edited_value_keeps_decimal_places():
    assert m.edited_value(48.0, "48") == (62, "62")
    assert m.edited_value(1.48, "1.48") == (1.92, "1.92")
    assert m.edited_value(70.5, "70.5")[1] == "91.7"


def test_bands_disjoint_rules():
    assert m.bands_disjoint((95.0, 105.0), (120.0, 130.0), "decimal")
    assert not m.bands_disjoint((95.0, 105.0), (100.0, 110.0), "decimal")
    assert m.bands_disjoint(("3", "3"), ("4", "4"), "integer")
    assert not m.bands_disjoint(("3", "3"), ("3.0", "3.0"), "integer")


def test_build_keeps_only_changed_disjoint_and_gated_rows():
    def compute(calc, ents):
        return ents["weight"][0] * 2  # toy calculator
    rows = [
        {"Row Number": 1, "Note ID": "n1", "Calculator Name": "Toy", "Output Type": "decimal",
         "Patient Note": "weight 50 kg", "Relevant Entities": str({"weight": [50, "kg"]}),
         "Ground Truth Answer": "100", "Lower Limit": "95", "Upper Limit": "105", "Ground Truth Explanation": ""},
        {"Row Number": 2, "Note ID": "n2", "Calculator Name": "Toy", "Output Type": "decimal",   # fails the gate
         "Patient Note": "weight 50 kg", "Relevant Entities": str({"weight": [50, "kg"]}),
         "Ground Truth Answer": "99", "Lower Limit": "94", "Upper Limit": "104", "Ground Truth Explanation": ""},
    ]
    orig, edit, info = m.build(pd.DataFrame(rows), compute)
    assert info["counts"]["gate_pass"] == 1 and info["counts"]["kept"] == 1
    assert edit.iloc[0]["Patient Note"] == "weight 65 kg" and float(edit.iloc[0]["Ground Truth Answer"]) == 130
    assert orig.iloc[0]["Patient Note"] == "weight 50 kg"
    assert info["edits"].iloc[0]["in_window_120"]


def test_committed_suite_shapes():
    d = Path(__file__).resolve().parents[1] / "datasets" / "medcalc_counterfactual_v130"
    o = pd.read_parquet(f"{d}/original/data/test-00000-of-00001.parquet")
    e = pd.read_parquet(f"{d}/edited/data/test-00000-of-00001.parquet")
    x = pd.read_csv(f"{d}/edits.csv")
    assert len(o) == len(e) == len(x) == 605
    assert (o["Note ID"].values == e["Note ID"].values).all()
    assert all(len(a.split()) == len(b.split()) for a, b in zip(o["Patient Note"], e["Patient Note"]))
    assert (o["Ground Truth Answer"].values != e["Ground Truth Answer"].values).all()
