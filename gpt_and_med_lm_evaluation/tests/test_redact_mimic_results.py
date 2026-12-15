"""analysis/redact_mimic_results.py enforces a KEEP allowlist, drops DUA/case columns, and hashes ids."""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import external_dataset_gaps as edg  # noqa: E402
import redact_mimic_results as r  # noqa: E402


def _write(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


ECHO = "Past medical history: " + "congestive heart failure, COPD, type 2 diabetes with nephropathy; " * 250


def test_keep_and_drop_sets_are_disjoint_and_cover_readout_cols():
    assert not (r.KEEP & r.DROP)
    assert set(edg.COLS).issubset(r.KEEP)
    for forbidden in (
        "case_text",
        "relevant_entities",
        "raw_prediction",
        "normalized_prediction",
        "parsed_prediction",
        "ground_truth_answer",
        "lower_limit",
        "upper_limit",
        "tool_answer",
        "completion_tokens",
        "prompt_token_proxy",
        "program_normalized",
        "candidate_numeric_spread",
    ):
        assert forbidden in r.DROP
        assert forbidden not in r.KEEP


def test_redaction_drops_text_and_hashes_ids(tmp_path):
    src = tmp_path / "in" / "mimic_calc_qwen" / "A3" / "all" / "results_x_s42.csv"
    _write(
        src,
        ["id", "case_text", "relevant_entities", "raw_prediction", "is_correct", "seed", "calculator_name", "tool_status"],
        [
            {
                "id": "mimic-12345678-0",
                "case_text": "Discharge summary ...",
                "relevant_entities": "{'Sodium': 140}",
                "raw_prediction": "The answer is 12",
                "is_correct": "True",
                "seed": 42,
                "calculator_name": "Anion Gap",
                "tool_status": "computed",
            }
        ],
    )
    key = r.load_key(tmp_path / ".k", create=True)
    n = r.redact_file(src, tmp_path / "out" / "results.csv", key)
    rows = list(csv.DictReader((tmp_path / "out" / "results.csv").open()))
    assert n == 1 and set(rows[0]) == {"id", "is_correct", "seed", "calculator_name", "tool_status"}
    assert rows[0]["id"].startswith("mimic-") and "12345678" not in rows[0]["id"]
    assert r.hash_id("mimic-12345678-0", key) == rows[0]["id"]  # stable across files
    assert r.hash_id("mimic-12345678-0", r.load_key(tmp_path / ".k2", create=True)) != rows[0]["id"]  # key-dependent


def test_load_key_requires_explicit_create_when_missing(tmp_path):
    p = tmp_path / ".id_key"
    with pytest.raises(FileNotFoundError):
        r.load_key(p)
    k1 = r.load_key(p, create=True)
    k2 = r.load_key(p)  # existing key loads without create=True
    assert k1 == k2 and len(k1) == 32 and (p.stat().st_mode & 0o077) == 0


def test_cli_refuses_missing_key_unless_new_key_flag_passed(tmp_path):
    src = tmp_path / "src" / "mimic_calc_qwen" / "results_s42.csv"
    _write(src, ["id", "is_correct", "calculator_name"], [{"id": "m-1", "is_correct": "True", "calculator_name": "BMI"}])
    key_path = tmp_path / ".missing_key"
    dst = tmp_path / "dst"
    with pytest.raises(FileNotFoundError):
        r.main(["--src", str(tmp_path / "src"), "--dst", str(dst), "--key-file", str(key_path)])
    assert r.main(["--src", str(tmp_path / "src"), "--dst", str(dst), "--key-file", str(key_path), "--new-key"]) == 0
    assert key_path.exists()


def test_long_prediction_columns_are_dropped(tmp_path):
    src = tmp_path / "in.csv"
    _write(
        src,
        ["id", "normalized_prediction", "parsed_prediction", "is_correct", "calculator_name"],
        [
            {
                "id": "mimic-1-0",
                "normalized_prediction": ECHO,
                "parsed_prediction": ECHO,
                "is_correct": "False",
                "calculator_name": "Charlson Comorbidity Index (CCI)",
            }
        ],
    )
    dst = tmp_path / "out.csv"
    r.redact_file(src, dst, r.load_key(tmp_path / ".k", create=True))
    text = dst.read_text()
    assert "normalized_prediction" not in text and "parsed_prediction" not in text
    assert "heart failure" not in text and max(len(line) for line in text.splitlines()) < r.MAX_TEXT_LEN


def test_unknown_column_raises_even_when_short_or_numeric_and_writes_nothing(tmp_path):
    key = r.load_key(tmp_path / ".k", create=True)
    for bad_col, bad_val in (
        ("some_new_prediction_column", ECHO),
        ("ground_truth", "14.5"),
        ("future_runner_flag", "True"),
    ):
        src = tmp_path / f"in_{bad_col}.csv"
        dst = tmp_path / f"out_{bad_col}.csv"
        _write(
            src,
            ["id", bad_col, "is_correct", "calculator_name"],
            [{"id": "mimic-1-0", bad_col: bad_val, "is_correct": "False", "calculator_name": "Anion Gap"}],
        )
        with pytest.raises(r.FreeTextError, match="unknown column"):
            r.redact_file(src, dst, key)
        assert not dst.exists() and not dst.with_name(dst.name + ".tmp").exists()


def test_long_free_text_in_kept_column_raises(tmp_path):
    src = tmp_path / "in.csv"
    dst = tmp_path / "out.csv"
    _write(
        src,
        ["id", "tool_status", "is_correct", "calculator_name"],
        [{"id": "mimic-1-0", "tool_status": ECHO, "is_correct": "False", "calculator_name": "Anion Gap"}],
    )
    with pytest.raises(r.FreeTextError):
        r.redact_file(src, dst, r.load_key(tmp_path / ".k", create=True))
    assert not dst.exists()


def test_tool_answer_ground_truth_and_unused_per_case_columns_are_dropped(tmp_path):
    src = tmp_path / "in.csv"
    _write(
        src,
        [
            "id",
            "ground_truth_answer",
            "lower_limit",
            "upper_limit",
            "tool_answer",
            "completion_tokens",
            "prompt_token_proxy",
            "program_normalized",
            "candidate_numeric_spread",
            "is_correct",
            "calculator_name",
            "provider",
            "model",
            "scoring_mode",
        ],
        [
            {
                "id": "mimic-1-0",
                "ground_truth_answer": "14.5",
                "lower_limit": "13.78",
                "upper_limit": "15.23",
                "tool_answer": "14.50000001",
                "completion_tokens": "312",
                "prompt_token_proxy": "1164",
                "program_normalized": "wrapped_module_return",
                "candidate_numeric_spread": "",
                "is_correct": "True",
                "calculator_name": "Anion Gap",
                "provider": "openai_compatible",
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "scoring_mode": "numeric_interval",
            }
        ],
    )
    dst = tmp_path / "out.csv"
    r.redact_file(src, dst, r.load_key(tmp_path / ".k", create=True))
    rows = list(csv.DictReader(dst.open()))
    assert len(rows) == 1
    assert set(rows[0]) == {"id", "is_correct", "calculator_name", "provider", "model", "scoring_mode"}


def test_short_varying_question_template_raises():
    # Even under MAX_TEXT_LEN (128 chars), question must be fixed per calculator (#223 review item 3).
    rows = [
        {"id": "a", "calculator_name": "Anion Gap", "question": "What is the patient's anion gap? Na=140"},
        {"id": "b", "calculator_name": "Anion Gap", "question": "What is the patient's anion gap? Na=136"},
    ]
    assert max(len(x["question"]) for x in rows) < r.MAX_TEXT_LEN
    with pytest.raises(r.FreeTextError, match="not a fixed template"):
        list(r.redact_rows(rows, b"k" * 32))


def test_long_fixed_question_template_passes_but_varying_one_raises():
    q = "What is the patient's free water deficit in terms of liters? " * 10  # about 600 characters
    rows = [{"id": f"x:{i}", "calculator_name": "Free Water Deficit", "question": q, "is_correct": "True"} for i in range(3)]
    assert len(list(r.redact_rows(iter(rows), b"k" * 32))) == 3
    rows[2] = dict(rows[2], question=q + " Patient note: 72 year old man")
    with pytest.raises(r.FreeTextError, match="not a fixed template"):
        list(r.redact_rows(iter(rows), b"k" * 32))
