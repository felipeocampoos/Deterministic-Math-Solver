"""analysis/external_dataset_gaps.py on a tiny synthetic result tree (no model runs needed)."""
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import external_dataset_gaps as x  # noqa: E402

CONFIG = {"A3": dict(entity_mode="gold", formula_present=True, open_book=True, program_open_book=False),
          "E4": dict(entity_mode="gold", formula_present=True, open_book=False, program_open_book=True),
          "E1": dict(entity_mode="none", formula_present=False, open_book=False, program_open_book=False)}


def write_tree(root: Path, dataset: str, fam: str, correct: dict):
    ds = root / "datasets" / dataset
    ds.mkdir(parents=True)
    rows = []
    for i in range(8):
        rows.append({"Note ID": f"n{i}", "Row Number": str(i), "Calculator Name": f"calc{i % 4}",
                     "Output Type": "decimal" if i % 2 == 0 else "integer"})
    ds.joinpath("test.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    for arm, per_seed in correct.items():
        m = x.ARM_METHODS[arm]
        for seed, flags in per_seed.items():
            d = root / "output" / "experiments" / f"{dataset}_{fam}" / arm / "test" / "openai_compatible" / "free_text" / m / "model" / "all"
            d.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame({"id": [f"n{i}:{i}" for i in range(8)], "seed": seed, "is_correct": flags,
                               "calculator_name": [f"calc{i % 4}" for i in range(8)],
                               "output_type": ["decimal" if i % 2 == 0 else "integer" for i in range(8)],
                               "tool_status": ["computed"] * 7 + ["no_value"], "run_id": f"{arm}-{seed}", **CONFIG[arm]})
            df.to_csv(d / f"results_2026_s{seed}.csv", index=False)


def test_compare_reports_gap_split_and_no_value_rate(tmp_path, monkeypatch):
    write_tree(tmp_path, "ext", "qwen", {
        "A3": {42: [1, 0, 1, 0, 1, 0, 0, 0], 43: [1, 0, 1, 0, 1, 0, 0, 0]},
        "E4": {42: [1, 1, 1, 1, 1, 0, 1, 0], 43: [1, 1, 1, 1, 1, 0, 1, 0]}})
    monkeypatch.chdir(tmp_path)
    kinds = x.dataset_rows("ext")
    row = x.compare("qwen", "E4", "A3", "ext", kinds, draws=200)
    assert row["n_cases"] == 8 and row["n_seeds"] == 2 and row["n_calc"] == 4
    assert row["diff_pp"] == 37.5 and row["solver_no_value_rate"] == 12.5
    assert row["decimal_n_cases"] == 4 and row["decimal_diff_pp"] == 25.0
    assert row["integer_n_cases"] == 4 and row["integer_diff_pp"] == 50.0
    assert "medcalc_diff_pp" not in row  # no MedCalc-Bench tree in the fixture
    assert x.compare("qwen", "E1", "A3", "ext", kinds, draws=200) is None


def test_rows_outside_the_committed_dataset_are_ignored(tmp_path, monkeypatch):
    write_tree(tmp_path, "ext", "qwen", {"A3": {42: [1, 0, 1, 0, 1, 0, 1, 0]}, "E4": {42: [1, 1, 0, 0, 1, 0, 1, 1]}})
    monkeypatch.chdir(tmp_path)
    kinds = x.dataset_rows("ext")
    kinds.pop("n7:7")  # the dropped case is the one E4 wins
    row = x.compare("qwen", "E4", "A3", "ext", kinds, draws=100)
    assert row["n_cases"] == 7 and row["diff_pp"] == 0.0


def test_redacted_fallback_without_test_jsonl(tmp_path, monkeypatch):
    write_tree(tmp_path, "ext", "qwen", {
        "A3": {42: [1, 0, 1, 0, 1, 0, 0, 0], 43: [1, 0, 1, 0, 1, 0, 0, 0]},
        "E4": {42: [1, 1, 1, 1, 1, 0, 1, 0], 43: [1, 1, 1, 1, 1, 0, 1, 0]}})
    (tmp_path / "datasets" / "ext" / "test.jsonl").unlink()
    monkeypatch.chdir(tmp_path)
    kinds = x.dataset_rows("ext")
    assert kinds is None
    row = x.compare("qwen", "E4", "A3", "ext", kinds, draws=200)
    assert row["n_cases"] == 8 and row["diff_pp"] == 37.5 and row["solver_no_value_rate"] == 12.5
    assert row["decimal_n_cases"] == 4 and row["decimal_diff_pp"] == 25.0
    assert row["integer_n_cases"] == 4 and row["integer_diff_pp"] == 50.0


def test_datasets_pooling_cli(tmp_path, monkeypatch):
    write_tree(tmp_path, "ext1", "qwen", {"A3": {42: [1, 0, 1, 0, 1, 0, 0, 0]}, "E4": {42: [1, 1, 1, 1, 1, 0, 1, 0]}})
    write_tree(tmp_path, "ext2", "qwen", {"A3": {42: [0, 0, 0, 0, 1, 1, 1, 1]}, "E4": {42: [1, 0, 0, 0, 1, 1, 1, 1]}})
    # Rename calculators/ids in ext2 so the two builds stay disjoint when pooled
    for p in (tmp_path / "output" / "experiments" / "ext2_qwen").rglob("results_*.csv"):
        df = pd.read_csv(p)
        df["id"] = "v2-" + df["id"]
        df["calculator_name"] = "v2-" + df["calculator_name"]
        df.to_csv(p, index=False)
    (tmp_path / "datasets" / "ext2" / "test.jsonl").unlink()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["external_dataset_gaps.py", "--datasets", "ext1", "ext2", "--name", "ext_all", "--families", "qwen", "--draws", "100"])
    x.main()
    out = pd.read_csv(tmp_path / "output" / "experiments" / "ext_all" / "gaps.csv")
    assert len(out) == 1 and out.loc[0, "dataset"] == "ext_all" and out.loc[0, "n_cases"] == 16 and out.loc[0, "n_calc"] == 8
