"""The three Formulate-Solve experiment arms.

E1 medcalc_tool_open_book_solve       formula given, model translates, SymPy computes
E2 medcalc_tool_formulate_solve_vote  k formulations, evaluate each, majority vote
E3 medcalc_tool_formulate_solve_repair one formulation plus corrective turns
"""
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from run_medcalc_bench_free_text import (
    VALID_METHODS,
    build_open_book_solve_prompt,
    build_formulate_repair_prompt,
    execute_method,
    solve_formulation,
    parse_formulate_solve_json,
)

NOTE = "A 72-year-old woman, 60 kg, 160 cm. Serum creatinine 1.2 mg/dL."
QUESTION = "What is the creatinine clearance?"
TREE = {"op": "div", "args": [{"var": "a"}, {"var": "b"}]}
VARS = {"a": 6.0, "b": 3.0}


def _reply(**over):
    p = {"calculation": "c", "formula_text": "a/b", "variables": VARS,
         "expression": TREE, "missing": [], "confidence": "HIGH"}
    p.update(over)
    return json.dumps(p)


def _args(method, **over):
    base = dict(method=method, max_case_words=250, tool_extraction_max_case_words=0,
                tool_formulate_max_tokens=768, formulate_repair_attempts=1,
                retry_attempts=1, retry_delay=0, icl_example_id=None, icl_seed=42,
                num_candidates=3, candidate_temperature=0.7, max_tokens=192,
                entity_mode="gold", suppress_formula=False, tool_fallback="abstain")
    base.update(over)
    return SimpleNamespace(**base)


def _row(**over):
    r = {"id": "x1", "case_text": NOTE, "question": QUESTION, "output_type": "decimal",
         "relevant_entities": "{'age': [72, 'years']}",
         "calculator_name": "Creatinine Clearance (Cockcroft-Gault Equation)",
         "category": "physical"}
    r.update(over)
    return r


def test_all_three_methods_are_registered():
    for m in ("medcalc_tool_open_book_solve", "medcalc_tool_formulate_solve_vote",
              "medcalc_tool_formulate_solve_repair"):
        assert m in VALID_METHODS


# --- shared solver semantics ---------------------------------------------

def test_solve_formulation_ignores_missing_names_the_tree_never_uses():
    payload = parse_formulate_solve_json(_reply(missing=["patient_name"]))
    result, status, error = solve_formulation(payload)
    assert result is not None and status == "computed" and error == ""


def test_solve_formulation_abstains_on_missing_names_the_tree_uses():
    payload = parse_formulate_solve_json(_reply(missing=["a"]))
    result, status, _ = solve_formulation(payload)
    assert result is None and status == "formulation_invalid"


# --- E1 -------------------------------------------------------------------

def test_e1_prompt_contains_the_formula_and_the_tree_contract():
    prompt = build_open_book_solve_prompt(
        case_text=NOTE, question=QUESTION, relevant_entities="{'age': [72, 'years']}",
        max_case_words=250, calculator_name="Body Mass Index (BMI)")
    assert "Formula:" in prompt
    assert "Do not compute the final number yourself" in prompt
    assert '{"var": "name"}' in prompt


def test_e1_matches_open_book_inputs_and_records_them(monkeypatch):
    seen = []
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model",
                        lambda **k: (seen.append(k["prompt"]), _reply())[1])
    result = execute_method(client=object(), model="m", row=_row(),
                            args=_args("medcalc_tool_open_book_solve"), icl_examples=None)
    # Open-book parity: gold entities present, formula not suppressed.
    assert "Relevant entities" in seen[0]
    assert result.metadata["entity_mode"] == "gold"
    assert result.metadata["suppress_formula"] is False
    assert result.metadata["open_book"] is True
    assert result.metadata["formulate_calculator_name_in_prompt"] is True
    assert result.metadata["selection_source"] == "tool_computed"
    assert float(result.normalized_prediction) == pytest.approx(2.0)
    assert result.metadata["llm_call_count"] == 1


# --- E2 -------------------------------------------------------------------

def test_e2_majority_vote_over_evaluated_trees(monkeypatch):
    replies = iter([
        _reply(variables={"a": 6.0, "b": 3.0}),   # 2
        _reply(variables={"a": 8.0, "b": 4.0}),   # 2
        _reply(variables={"a": 9.0, "b": 3.0}),   # 3
    ])
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", lambda **k: next(replies))
    result = execute_method(client=object(), model="m", row=_row(),
                            args=_args("medcalc_tool_formulate_solve_vote"), icl_examples=None)
    assert result.metadata["llm_call_count"] == 3
    assert result.metadata["selection_source"] == "candidate_consensus"
    assert result.metadata["candidate_parse_count"] == 3
    assert float(result.normalized_prediction) == pytest.approx(2.0)
    assert len(json.loads(result.metadata["formulate_candidate_answers"])) == 3
    assert result.metadata["entity_mode"] == "none"


def test_e2_counts_only_candidates_that_computed(monkeypatch):
    replies = iter([_reply(), "garbage", _reply()])
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", lambda **k: next(replies))
    result = execute_method(client=object(), model="m", row=_row(),
                            args=_args("medcalc_tool_formulate_solve_vote"), icl_examples=None)
    assert result.metadata["llm_call_count"] == 3       # cost is still 3
    assert result.metadata["candidate_parse_count"] == 2
    assert float(result.normalized_prediction) == pytest.approx(2.0)


def test_e2_abstains_when_nothing_computes(monkeypatch):
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", lambda **k: "no json")
    result = execute_method(client=object(), model="m", row=_row(),
                            args=_args("medcalc_tool_formulate_solve_vote"), icl_examples=None)
    assert result.metadata["abstained"] is True
    assert result.metadata["selection_source"] == "tool_abstained"
    assert result.normalized_prediction == ""


# --- E3 -------------------------------------------------------------------

def test_e3_repairs_after_a_failed_first_attempt(monkeypatch):
    replies = iter(["not json at all", _reply()])
    seen = []
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model",
                        lambda **k: (seen.append(k["prompt"]), next(replies))[1])
    result = execute_method(client=object(), model="m", row=_row(),
                            args=_args("medcalc_tool_formulate_solve_repair"), icl_examples=None)
    assert result.metadata["llm_call_count"] == 2
    assert result.metadata["formulate_repair_attempts_used"] == 1
    assert result.metadata["retry_invoked"] is True
    assert result.metadata["selection_source"] == "tool_computed"
    assert "Error from the evaluator" in seen[1]
    assert "not json at all" in seen[1]


def test_e3_costs_one_call_when_the_first_attempt_succeeds(monkeypatch):
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", lambda **k: _reply())
    result = execute_method(client=object(), model="m", row=_row(),
                            args=_args("medcalc_tool_formulate_solve_repair"), icl_examples=None)
    assert result.metadata["llm_call_count"] == 1
    assert result.metadata["formulate_repair_attempts_used"] == 0
    assert result.metadata["retry_invoked"] is False


def test_e3_gives_up_after_the_configured_attempts(monkeypatch):
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", lambda **k: "still not json")
    result = execute_method(client=object(), model="m", row=_row(),
                            args=_args("medcalc_tool_formulate_solve_repair",
                                       formulate_repair_attempts=2), icl_examples=None)
    assert result.metadata["llm_call_count"] == 3
    assert result.metadata["formulate_repair_attempts_used"] == 2
    assert result.metadata["abstained"] is True


def test_e3_with_zero_attempts_is_the_plain_arm(monkeypatch):
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", lambda **k: "no json")
    result = execute_method(client=object(), model="m", row=_row(),
                            args=_args("medcalc_tool_formulate_solve_repair",
                                       formulate_repair_attempts=0), icl_examples=None)
    assert result.metadata["llm_call_count"] == 1
    assert result.metadata["abstained"] is True


def test_repair_prompt_carries_the_original_and_the_error():
    p = build_formulate_repair_prompt(previous_prompt="ORIG", previous_raw="BAD", error="boom")
    assert "ORIG" in p and "BAD" in p and "boom" in p


# --- all three abstain on dates without spending a call -------------------

@pytest.mark.parametrize("method", [
    "medcalc_tool_open_book_solve",
    "medcalc_tool_formulate_solve_vote",
    "medcalc_tool_formulate_solve_repair",
])
def test_date_outputs_abstain_with_no_call(monkeypatch, method):
    def fail(**k):
        raise AssertionError("must not call the model")
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fail)
    result = execute_method(client=object(), model="m",
                            row=_row(output_type="date", calculator_name="Estimated Due Date"),
                            args=_args(method), icl_examples=None)
    assert result.metadata["llm_call_count"] == 0
    assert result.metadata["tool_status"] == "unsupported_output_type"
