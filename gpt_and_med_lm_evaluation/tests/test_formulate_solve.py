"""Formulate-Solve (medcalc_tool_formulate_solve).

The arm's contract: the model is told nothing about which calculator applies,
receives no formula text and no variable list, writes the formula itself as an
expression tree, and general_math_tool evaluates the tree exactly. These tests
pin that contract and the abstain paths, with call_model stubbed.
"""
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import general_math_tool as harness_math
import run_medcalc_bench_free_text as harness
from general_math_tool import (
    VARIABLE_NAME_PATTERN,
    MathToolError,
    canonicalize_variable_name,
    evaluate_math_ast,
)
from run_medcalc_bench_free_text import (
    FORMULATE_SOLVE_OPERATORS,
    TOOL_FORMULATE_SOLVE_METHODS,
    VALID_METHODS,
    build_formulate_solve_prompt,
    execute_method,
    parse_formulate_solve_json,
)


NOTE = (
    "A 72-year-old woman, 60 kg, 160 cm, presents with dehydration. "
    "Labs: serum creatinine 1.2 mg/dL, sodium 140 mEq/L."
)
QUESTION = "What is the patient's creatinine clearance using the Cockcroft-Gault equation?"


def _args(**overrides):
    base = dict(
        method="medcalc_tool_formulate_solve",
        max_case_words=250,
        tool_extraction_max_case_words=0,
        tool_formulate_max_tokens=768,
        retry_attempts=1,
        retry_delay=0,
        icl_example_id=None,
        icl_seed=42,
        num_candidates=3,
        candidate_temperature=0.7,
        max_tokens=192,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _row(**overrides):
    row = {
        "id": "formulate-1",
        "case_text": NOTE,
        "question": QUESTION,
        "output_type": "decimal",
        "relevant_entities": "{'age': [72, 'years'], 'weight': [60, 'kg']}",
        "calculator_name": "Creatinine Clearance (Cockcroft-Gault Equation)",
        "category": "physical",
    }
    row.update(overrides)
    return row


# Cockcroft-Gault for a 72-year-old, 60 kg woman with creatinine 1.2:
# (140 - 72) * 60 * 0.85 / (72 * 1.2) = 40.1388...
CRCL_TREE = {
    "op": "div",
    "args": [
        {"op": "mul", "args": [
            {"op": "sub", "args": [{"number": 140}, {"var": "age"}]},
            {"var": "weight_kg"},
            {"var": "sex_factor"},
        ]},
        {"op": "mul", "args": [{"number": 72}, {"var": "creatinine_mg_dl"}]},
    ],
}
CRCL_VARIABLES = {"age": 72, "weight_kg": 60, "sex_factor": 0.85, "creatinine_mg_dl": 1.2}
CRCL_EXPECTED = (140 - 72) * 60 * 0.85 / (72 * 1.2)


def _model_reply(**overrides):
    payload = {
        "calculation": "Cockcroft-Gault creatinine clearance",
        "formula_text": "((140 - age) * weight * 0.85 if female) / (72 * creatinine)",
        "variables": CRCL_VARIABLES,
        "expression": CRCL_TREE,
        "missing": [],
        "confidence": "HIGH",
    }
    payload.update(overrides)
    return "Here is the formulation.\n" + json.dumps(payload)


# --- registration --------------------------------------------------------

def test_method_is_registered():
    assert "medcalc_tool_formulate_solve" in VALID_METHODS
    assert TOOL_FORMULATE_SOLVE_METHODS == {"medcalc_tool_formulate_solve"}


# --- prompt contract: no oracle ------------------------------------------

def test_prompt_carries_no_calculator_name_formula_or_variable_list():
    prompt = build_formulate_solve_prompt(
        case_text=NOTE, question=QUESTION, max_case_words=0
    )
    assert NOTE in prompt
    assert QUESTION in prompt
    # None of the A5 / open-book scaffolding may leak in.
    assert "Calculator:" not in prompt
    assert "Formula:\n" not in prompt
    assert "deterministic solver requires" not in prompt
    assert "Relevant entities" not in prompt
    # The allow-listed operators are spelled out so the model can only emit
    # nodes the evaluator accepts.
    for op in FORMULATE_SOLVE_OPERATORS:
        assert f'"{op}"' in prompt
    assert "Do not compute the final number yourself" in prompt


def test_prompt_builder_signature_cannot_accept_calculator_name():
    import inspect

    params = inspect.signature(build_formulate_solve_prompt).parameters
    # unit_aware is a prompt ablation switch, not an input channel: it adds a
    # units paragraph and never carries a calculator name or formula.
    assert set(params) == {"case_text", "question", "max_case_words", "unit_aware"}


def test_prompt_respects_word_cap():
    long_note = " ".join(f"w{i}" for i in range(400))
    capped = build_formulate_solve_prompt(case_text=long_note, question="Q?", max_case_words=250)
    full = build_formulate_solve_prompt(case_text=long_note, question="Q?", max_case_words=0)
    assert "w399" in full
    assert "w399" not in capped
    assert "w249" in capped


# --- parser --------------------------------------------------------------

def test_parser_accepts_well_formed_reply():
    parsed = parse_formulate_solve_json(_model_reply())
    assert parsed["schema_valid"] is True
    assert parsed["variables"] == {k: float(v) for k, v in CRCL_VARIABLES.items()}
    assert parsed["expression"] == CRCL_TREE
    assert parsed["missing"] == []
    assert parsed["confidence"] == "HIGH"
    assert parsed["calculation"].startswith("Cockcroft")


def test_parser_coerces_numeric_strings_and_bools():
    parsed = parse_formulate_solve_json(
        _model_reply(variables={"age": "72", "female": True, "weight_kg": 60.0})
    )
    assert parsed["variables"] == {"age": 72.0, "female": 1.0, "weight_kg": 60.0}


def test_parser_moves_non_numeric_values_to_missing_and_downgrades_confidence():
    parsed = parse_formulate_solve_json(
        _model_reply(variables={"age": 72, "weight_kg": "unknown"}, confidence="HIGH")
    )
    assert parsed["variables"] == {"age": 72.0}
    assert parsed["missing"] == ["weight_kg"]
    assert parsed["confidence"] == "MEDIUM"


def test_parser_rejects_missing_expression():
    parsed = parse_formulate_solve_json(_model_reply(expression="not a tree"))
    assert parsed["schema_valid"] is False
    assert parsed["expression"] is None


def test_parser_returns_empty_on_garbage():
    assert parse_formulate_solve_json("no json here") == {}
    assert parse_formulate_solve_json("{unbalanced") == {}
    assert parse_formulate_solve_json("[1, 2, 3]") == {}


def test_parser_takes_first_balanced_object_even_with_trailing_text():
    raw = _model_reply() + "\n\nNote: {\"stray\": 1}"
    parsed = parse_formulate_solve_json(raw)
    assert parsed["schema_valid"] is True
    assert "stray" not in parsed


# --- evaluator sanity (the tool lifted from the general-math branch) ------

def test_evaluator_computes_crcl_tree():
    result = evaluate_math_ast(CRCL_TREE, CRCL_VARIABLES)
    assert result.numeric_answer == pytest.approx(CRCL_EXPECTED)


def test_evaluator_rejects_unknown_operator():
    with pytest.raises(MathToolError):
        evaluate_math_ast({"op": "if", "args": [{"number": 1}, {"number": 2}]}, {})


# --- end to end through execute_method ------------------------------------

def test_execute_method_formulates_and_computes(monkeypatch):
    prompts = []

    def fake_call_model(**kwargs):
        prompts.append(kwargs)
        return _model_reply()

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    result = execute_method(client=object(), model="demo", row=_row(), args=_args(), icl_examples=None)

    assert len(prompts) == 1
    assert prompts[0]["temperature"] == 0.0
    assert prompts[0]["max_tokens"] == 768
    # The prompt the model saw carries neither the gold entities nor the
    # calculator-name scaffolding.
    assert "Relevant entities" not in prompts[0]["prompt"]
    assert "Calculator:" not in prompts[0]["prompt"]

    assert result.metadata["selection_source"] == "tool_computed"
    assert result.metadata["tool_status"] == "computed"
    assert result.metadata["llm_call_count"] == 1
    assert result.metadata["entity_mode"] == "none"
    assert result.metadata["abstained"] is False
    assert result.metadata["formulate_schema_valid"] is True
    assert json.loads(result.metadata["formulate_expression_json"]) == CRCL_TREE
    assert float(result.normalized_prediction) == pytest.approx(CRCL_EXPECTED, rel=1e-6)


def test_execute_method_abstains_when_inputs_missing(monkeypatch):
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: _model_reply(missing=["creatinine_mg_dl"]),
    )
    result = execute_method(client=object(), model="demo", row=_row(), args=_args(), icl_examples=None)
    assert result.metadata["selection_source"] == "tool_abstained"
    assert result.metadata["abstained"] is True
    assert result.metadata["tool_status"] == "formulation_invalid"
    assert "creatinine_mg_dl" in result.metadata["tool_error"]
    assert result.normalized_prediction == ""
    assert result.metadata["llm_call_count"] == 1


def test_execute_method_computes_when_missing_is_irrelevant_to_tree(monkeypatch):
    # The model sometimes flags a field the calculation never needed (e.g.
    # the patient's name) under "missing" even though everything the tree
    # actually references is present -- that must not trigger an abstain.
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: _model_reply(missing=["name"]),
    )
    result = execute_method(client=object(), model="demo", row=_row(), args=_args(), icl_examples=None)
    assert result.metadata["selection_source"] == "tool_computed"
    assert result.metadata["tool_status"] == "computed"
    assert result.metadata["abstained"] is False
    assert float(result.normalized_prediction) == pytest.approx(CRCL_EXPECTED, rel=1e-6)
    # The raw self-report is still preserved for audit even though it didn't
    # trigger an abstain.
    assert json.loads(result.metadata["formulate_missing_json"]) == ["name"]


def test_execute_method_abstains_on_evaluator_error(monkeypatch):
    bad_tree = {"op": "div", "args": [{"var": "age"}, {"var": "not_declared"}]}
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: _model_reply(expression=bad_tree),
    )
    result = execute_method(client=object(), model="demo", row=_row(), args=_args(), icl_examples=None)
    assert result.metadata["abstained"] is True
    assert result.metadata["tool_status"] == "computation_error"
    assert "not_declared" in result.metadata["tool_error"]


def test_execute_method_abstains_on_unparseable_reply(monkeypatch):
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", lambda **kwargs: "I cannot help.")
    result = execute_method(client=object(), model="demo", row=_row(), args=_args(), icl_examples=None)
    assert result.metadata["abstained"] is True
    assert result.metadata["tool_status"] == "formulation_invalid"
    assert result.metadata["formulate_schema_valid"] is False


def test_execute_method_abstains_on_date_output_without_calling_model(monkeypatch):
    def fail(**kwargs):
        raise AssertionError("model must not be called for date outputs")

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fail)
    result = execute_method(
        client=object(), model="demo",
        row=_row(output_type="date", calculator_name="Estimated Due Date"),
        args=_args(), icl_examples=None,
    )
    assert result.metadata["abstained"] is True
    assert result.metadata["llm_call_count"] == 0
    assert result.metadata["tool_status"] == "unsupported_output_type"
    assert result.metadata["entity_mode"] == "none"


def test_execute_method_honours_word_cap_for_matched_runs(monkeypatch):
    prompts = []
    long_note = " ".join(f"w{i}" for i in range(400))

    def fake_call_model(**kwargs):
        prompts.append(kwargs["prompt"])
        return _model_reply()

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    execute_method(
        client=object(), model="demo", row=_row(case_text=long_note),
        args=_args(tool_extraction_max_case_words=250), icl_examples=None,
    )
    assert "w399" not in prompts[0]
    assert "w249" in prompts[0]


def test_integer_output_type_rounds_like_other_tool_arms(monkeypatch):
    tree = {"op": "add", "args": [{"var": "a"}, {"var": "b"}, {"var": "c"}]}
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: _model_reply(expression=tree, variables={"a": 1, "b": 1, "c": 0}),
    )
    result = execute_method(
        client=object(), model="demo",
        row=_row(output_type="integer", question="What is the CHA2DS2-VASc score?"),
        args=_args(), icl_examples=None,
    )
    assert result.metadata["selection_source"] == "tool_computed"
    assert result.normalized_prediction.strip() in {"2", "2.0"}


# --- comparison indicators (threshold and scoring rules) -------------------

SCORE_TREE = {
    "op": "add",
    "args": [
        {"op": "mul", "args": [{"number": 2}, {"op": "ge", "args": [{"var": "age"}, {"number": 75}]}]},
        {"op": "mul", "args": [{"number": 1}, {"op": "eq", "args": [{"var": "female"}, {"number": 1}]}]},
    ],
}


@pytest.mark.parametrize(
    "age,female,expected",
    [(80, 1, 3.0), (70, 1, 1.0), (80, 0, 2.0), (70, 0, 0.0), (75, 0, 2.0)],
)
def test_comparison_indicators_encode_threshold_scoring(age, female, expected):
    result = evaluate_math_ast(SCORE_TREE, {"age": age, "female": female})
    assert result.numeric_answer == pytest.approx(expected)


@pytest.mark.parametrize("op,a,b,expected", [
    ("lt", 3, 5, 1.0), ("lt", 5, 3, 0.0),
    ("le", 5, 5, 1.0), ("gt", 5, 3, 1.0),
    ("ge", 5, 5, 1.0), ("eq", 5, 5, 1.0),
    ("ne", 5, 3, 1.0), ("ne", 5, 5, 0.0),
])
def test_each_comparison_operator_returns_an_indicator(op, a, b, expected):
    tree = {"op": op, "args": [{"var": "a"}, {"var": "b"}]}
    assert evaluate_math_ast(tree, {"a": a, "b": b}).numeric_answer == pytest.approx(expected)


def test_comparison_operators_are_advertised_in_the_prompt():
    prompt = build_formulate_solve_prompt(case_text=NOTE, question=QUESTION, max_case_words=0)
    for op in ("lt", "le", "gt", "ge", "eq", "ne"):
        assert f'"{op}"' in prompt
    assert "returns 1 when it holds and 0 otherwise" in prompt


def test_prompt_no_longer_asks_the_model_to_preresolve_conditions():
    # The smoke run showed small models handle this badly; the tree now carries
    # the condition instead.
    prompt = build_formulate_solve_prompt(case_text=NOTE, question=QUESTION, max_case_words=0)
    assert "Resolve any condition" not in prompt


def test_comparison_tree_runs_end_to_end(monkeypatch):
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: _model_reply(expression=SCORE_TREE, variables={"age": 80, "female": 1}),
    )
    result = execute_method(
        client=object(), model="demo",
        row=_row(output_type="integer", question="What is the score?"),
        args=_args(), icl_examples=None,
    )
    assert result.metadata["selection_source"] == "tool_computed"
    assert result.normalized_prediction.strip() in {"3", "3.0"}


# --- clinical variable names (issue: 40% of computation_error rows) --------
#
# The evaluator used to demand Python-identifier variable names, so every
# tree naming "Na+", "measured calcium" or "Total Cholesterol" was thrown
# away as "invalid variable name" even when the formulation was right. Names
# are now canonicalized onto safe symbols instead of refused.

@pytest.mark.parametrize(
    "name",
    ["Na+", "measured calcium", "Total Cholesterol", "HCO3-", "Weight (kg)", "% body fat"],
)
def test_clinical_variable_names_are_canonicalized_not_rejected(name):
    assert canonicalize_variable_name(name)
    result = evaluate_math_ast(
        {"op": "mul", "args": [{"var": name}, {"number": 2}]}, {name: 3.5}
    )
    assert result.numeric_answer == pytest.approx(7.0)
    assert result.variables_used == {name: 3.5}
    assert result.canonical_names[name] == canonicalize_variable_name(name)


def test_anion_gap_tree_with_spaced_and_charged_names_evaluates():
    tree = {
        "op": "sub",
        "args": [
            {"var": "Na+"},
            {"op": "add", "args": [{"var": "Cl-"}, {"var": "HCO3-"}]},
        ],
    }
    result = evaluate_math_ast(tree, {"Na+": 140, "Cl-": 104, "HCO3-": 24})
    assert result.numeric_answer == pytest.approx(12.0)


def test_var_reference_resolves_against_identically_keyed_binding():
    tree = {"op": "div", "args": [{"var": "Total Cholesterol"}, {"number": 2}]}
    result = evaluate_math_ast(tree, {"Total Cholesterol": 200})
    assert result.numeric_answer == pytest.approx(100.0)


def test_var_reference_resolves_across_spelling_of_the_same_name():
    tree = {"op": "add", "args": [{"var": "Measured Calcium"}, {"number": 1}]}
    result = evaluate_math_ast(tree, {"measured_calcium": 7.6})
    assert result.numeric_answer == pytest.approx(8.6)


def test_canonicalization_is_deterministic_and_shape_safe():
    for name in ["Na+", "3 doses per day", "", "___", "%%%", "x" * 200]:
        canonical = canonicalize_variable_name(name)
        assert canonical == canonicalize_variable_name(name)
        assert VARIABLE_NAME_PATTERN.fullmatch(canonical), canonical


def test_colliding_original_names_raise_instead_of_merging_silently():
    with pytest.raises(MathToolError) as excinfo:
        evaluate_math_ast(
            {"var": "measured calcium"},
            {"measured calcium": 7.6, "Measured Calcium": 8.2},
        )
    message = str(excinfo.value)
    assert "measured calcium" in message and "Measured Calcium" in message
    assert "measured_calcium" in message


def test_unknown_variable_error_reports_the_name_the_model_wrote():
    with pytest.raises(MathToolError) as excinfo:
        evaluate_math_ast({"var": "Serum Osmolality"}, {"Na+": 140})
    assert "Serum Osmolality" in str(excinfo.value)


# --- operator synonyms for ops the solver already has ----------------------

@pytest.mark.parametrize(
    "alias,canonical,args",
    [
        ("/", "div", [{"number": 10}, {"number": 4}]),
        ("*", "mul", [{"number": 3}, {"number": 4}]),
        ("+", "add", [{"number": 3}, {"number": 4}]),
        ("-", "sub", [{"number": 10}, {"number": 4}]),
        ("^", "pow", [{"number": 2}, {"number": 3}]),
        ("ln", "log", [{"number": 7}]),
    ],
)
def test_operator_aliases_match_their_existing_operator(alias, canonical, args):
    aliased = evaluate_math_ast({"op": alias, "args": args}, {})
    direct = evaluate_math_ast({"op": canonical, "args": args}, {})
    assert aliased.numeric_answer == pytest.approx(direct.numeric_answer)
    assert aliased.answer == direct.answer


@pytest.mark.parametrize("op", ["or", "and", "not", "if", "sum", "log10", "date_diff", "round"])
def test_unsupported_operators_still_raise(op):
    with pytest.raises(MathToolError) as excinfo:
        evaluate_math_ast({"op": op, "args": [{"number": 1}, {"number": 0}]}, {})
    assert "unsupported operator" in str(excinfo.value)
    assert op in str(excinfo.value)


def test_alias_arity_is_still_enforced():
    with pytest.raises(MathToolError) as excinfo:
        evaluate_math_ast({"op": "/", "args": [{"number": 1}]}, {})
    message = str(excinfo.value)
    assert "'/'" in message and "requires 2 to 2 arguments" in message


# --- safety limits survive the canonicalization change ---------------------

def test_node_limit_still_raises():
    # Wide, not deep: 8**3 == 512 nodes at depth 3, so the node cap trips
    # while the depth cap is nowhere near.
    tree = {"number": 1}
    for _ in range(3):
        tree = {"op": "add", "args": [tree] * 8}
    with pytest.raises(MathToolError) as excinfo:
        evaluate_math_ast(tree, {})
    assert f"more than {harness_math.MAX_EXPRESSION_NODES} nodes" in str(excinfo.value)


def test_depth_limit_still_raises():
    tree = {"number": 1}
    for _ in range(harness_math.MAX_EXPRESSION_DEPTH + 2):
        tree = {"op": "neg", "args": [tree]}
    with pytest.raises(MathToolError) as excinfo:
        evaluate_math_ast(tree, {})
    assert "depth" in str(excinfo.value)


def test_variable_count_limit_still_raises():
    variables = {f"lab value {index}": 1.0 for index in range(harness_math.MAX_VARIABLES + 1)}
    with pytest.raises(MathToolError) as excinfo:
        evaluate_math_ast({"number": 1}, variables)
    assert "variables" in str(excinfo.value)


def test_exponent_limit_still_raises():
    tree = {
        "op": "^",
        "args": [{"number": 2}, {"number": harness_math.MAX_ABS_EXPONENT + 1}],
    }
    with pytest.raises(MathToolError) as excinfo:
        evaluate_math_ast(tree, {})
    assert "exponent" in str(excinfo.value)


def test_canonicalized_names_do_not_widen_the_operator_allow_list():
    with pytest.raises(MathToolError):
        evaluate_math_ast(
            {"op": "sympify", "args": [{"var": "Na+"}]}, {"Na+": 140}
        )


def test_clinical_names_run_end_to_end_through_execute_method(monkeypatch):
    tree = {
        "op": "add",
        "args": [
            {"var": "Measured Calcium"},
            {
                "op": "mul",
                "args": [
                    {"number": 0.8},
                    {"op": "-", "args": [{"number": 4}, {"var": "Albumin (g/dL)"}]},
                ],
            },
        ],
    }
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: _model_reply(
            expression=tree, variables={"Measured Calcium": 7.6, "Albumin (g/dL)": 2.8}
        ),
    )
    result = execute_method(
        client=object(), model="demo",
        row=_row(question="What is the corrected calcium?"),
        args=_args(), icl_examples=None,
    )
    assert result.metadata["tool_status"] == "computed"
    assert result.metadata["tool_error"] == ""
    assert float(result.normalized_prediction) == pytest.approx(8.56)


# --- variable binding ---------------------------------------------------------

def test_a_reference_that_flips_a_charge_sign_does_not_bind_to_the_declared_name():
    """Canonicalization folds "Na+" and "Na-" onto the same symbol. Binding an
    undeclared reference to a differently-signed declared name returns a
    confident number for the wrong quantity, so it must abstain instead."""
    with pytest.raises(MathToolError) as excinfo:
        evaluate_math_ast(
            {"op": "sub", "args": [{"var": "Na-"}, {"var": "K+"}]},
            {"Na+": 140, "K+": 4},
        )
    assert "Na-" in str(excinfo.value)

    with pytest.raises(MathToolError):
        evaluate_math_ast(
            {"op": "mul", "args": [{"var": "HCO3+"}, {"number": 2}]},
            {"HCO3-": 24, "pH": 7.4},
        )


def test_an_unsigned_or_respelled_reference_still_resolves():
    """The sign guard must not undo the canonicalization it sits on top of:
    a reference that drops the sign, or spells the name differently, is the
    case canonicalization exists for."""
    assert evaluate_math_ast(
        {"op": "mul", "args": [{"var": "HCO3"}, {"number": 2}]}, {"HCO3-": 24}
    ).numeric_answer == 48.0
    assert evaluate_math_ast(
        {"op": "mul", "args": [{"var": "weight_kg"}, {"number": 2}]}, {"Weight (kg)": 80}
    ).numeric_answer == 160.0
    assert evaluate_math_ast(
        {"op": "sub", "args": [{"var": "Na+"}, {"var": "K+"}]}, {"Na+": 140, "K+": 4}
    ).numeric_answer == 136.0


def test_parse_numeric_candidate_reads_thousands_separators_whole():
    # Before this, "1,000" parsed as 0.0: the comma split the token and the
    # last group won. Only the strict grouped shape is a separator; any other
    # digit,digit form is ambiguous and rejected, which the router treats as a
    # parse failure rather than a number.
    assert harness_math.parse_numeric_candidate("1,000") == 1000.0
    assert harness_math.parse_numeric_candidate("Final answer: 1,234,567.89") == 1234567.89
    assert harness_math.parse_numeric_candidate("-2,500") == -2500.0
    assert harness_math.parse_numeric_candidate("12,5") is None
    assert harness_math.parse_numeric_candidate("1,00") is None
    assert harness_math.parse_numeric_candidate("75, then 80") == 80.0
