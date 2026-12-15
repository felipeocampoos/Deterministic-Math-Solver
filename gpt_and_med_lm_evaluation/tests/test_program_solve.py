"""Program-Solve (medcalc_tool_program_solve) and its sandbox.

The arm keeps Formulate-Solve's blindness (no calculator name, no formula, no
variable list) and swaps the JSON expression tree for a Python function that
program_sandbox runs under a builtins allow-list, an import allow-list, and
CPU, memory and line-count limits. These tests pin the sandbox boundary, the
answer kinds (number, date, gestational-age tuple), and the abstain paths, with
call_model stubbed.
"""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import program_sandbox as sandbox
from run_medcalc_bench_free_text import (
    ALL_FORMULATE_FAMILY_METHODS,
    ENTITY_MODE_NONE_METHODS,
    TOOL_PROGRAM_SOLVE_METHODS,
    VALID_METHODS,
    build_formulate_solve_prompt,
    build_program_solve_prompt,
    execute_method,
)


NOTE = (
    "A 72-year-old woman, 60 kg, 160 cm, presents with dehydration. "
    "Labs: serum creatinine 1.2 mg/dL, sodium 140 mEq/L, albumin 28 g/L."
)
QUESTION = "What is the patient's creatinine clearance using the Cockcroft-Gault equation?"
CRCL_EXPECTED = (140 - 72) * 60 * 0.85 / (72 * 1.2)

CRCL_PROGRAM = '''```python
# Calculation: creatinine clearance, Cockcroft-Gault
# Formula: (140 - age) * weight * (0.85 if female) / (72 * creatinine)
def solve():
    age = 72  # years
    weight = 60  # kg
    creatinine = 1.2  # mg/dL
    female = True
    crcl = (140 - age) * weight / (72 * creatinine)
    if female:
        crcl *= 0.85
    return crcl
```'''


def _args(**overrides):
    base = dict(
        method="medcalc_tool_program_solve",
        max_case_words=250,
        tool_extraction_max_case_words=0,
        tool_program_max_tokens=1024,
        unit_aware_extraction=False,
        retry_attempts=1,
        retry_delay=0,
        icl_example_id=None,
        icl_seed=42,
        num_candidates=1,
        candidate_temperature=0.0,
        max_tokens=192,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _row(**overrides):
    row = {
        "id": "program-1",
        "case_text": NOTE,
        "question": QUESTION,
        "output_type": "decimal",
        "relevant_entities": "{'age': [72, 'years'], 'weight': [60, 'kg']}",
        "calculator_name": "Creatinine Clearance (Cockcroft-Gault Equation)",
        "category": "physical",
    }
    row.update(overrides)
    return row


# --- registration -----------------------------------------------------------


def test_method_is_registered_and_entity_free():
    assert "medcalc_tool_program_solve" in VALID_METHODS
    assert TOOL_PROGRAM_SOLVE_METHODS <= ALL_FORMULATE_FAMILY_METHODS
    assert TOOL_PROGRAM_SOLVE_METHODS <= ENTITY_MODE_NONE_METHODS


def test_prompt_carries_no_calculator_name_formula_or_variable_list():
    prompt = build_program_solve_prompt(case_text=NOTE, question=QUESTION, max_case_words=0)
    assert "Cockcroft" in prompt  # only because the question names it
    assert "Calculator:" not in prompt
    assert "Relevant entities" not in prompt
    assert "140 - age" not in prompt
    assert "def solve():" in prompt
    assert "Only math, datetime, time and calendar may be imported" in prompt


def test_unit_aware_flag_adds_the_units_step_to_both_prompts():
    plain = build_program_solve_prompt(case_text=NOTE, question=QUESTION, max_case_words=0)
    aware = build_program_solve_prompt(
        case_text=NOTE, question=QUESTION, max_case_words=0, unit_aware=True
    )
    assert "albumin_g_l" not in plain
    assert "albumin_g_l" in aware
    tree_plain = build_formulate_solve_prompt(case_text=NOTE, question=QUESTION, max_case_words=0)
    tree_aware = build_formulate_solve_prompt(
        case_text=NOTE, question=QUESTION, max_case_words=0, unit_aware=True
    )
    assert '"value_in_note"' not in tree_plain
    assert '"value_in_note"' in tree_aware
    # The units paragraph names conversions, never a calculator's formula.
    assert "140 - age" not in tree_aware and "140 - age" not in aware


# --- sandbox ----------------------------------------------------------------


def test_extract_program_source_prefers_the_fenced_block():
    assert sandbox.extract_program_source(CRCL_PROGRAM).startswith("# Calculation")
    assert sandbox.extract_program_source("def solve():\n    return 1\n").startswith("def solve")
    assert sandbox.extract_program_source("I cannot help.") == ""


def test_sandbox_computes_number_date_and_duration():
    number = sandbox.run_program("def solve():\n    return 2.5 * (4 - 2.0) + 12\n")
    assert number.status == sandbox.STATUS_COMPUTED
    assert number.answer == "17" and number.answer_kind == "number"

    date = sandbox.run_program(
        "from datetime import date, timedelta\n"
        "def solve():\n    return date(2010, 3, 2) + timedelta(days=280)\n"
    )
    assert date.status == sandbox.STATUS_COMPUTED
    assert date.answer == "12/07/2010" and date.answer_kind == "date"

    duration = sandbox.run_program("def solve():\n    return (31 // 7, 31 % 7)\n")
    assert duration.status == sandbox.STATUS_COMPUTED
    assert duration.answer == "(4 weeks, 3 days)" and duration.answer_kind == "duration"


@pytest.mark.parametrize(
    "source, fragment",
    [
        ("import os\ndef solve():\n    return 1\n", "import of 'os'"),
        ("from subprocess import run\ndef solve():\n    return 1\n", "import from 'subprocess'"),
        ("def solve():\n    return open('/etc/hostname').read()\n", "name 'open'"),
        ("def solve():\n    return eval('1+1')\n", "name 'eval'"),
        ("def solve():\n    return __import__('os').getcwd()\n", "name '__import__'"),
        ("def solve():\n    return ().__class__.__bases__\n", "attribute '__"),
        ("def solve():\n    return '{0.__class__.__mro__}'.format(1)\n", "attribute 'format'"),
        ("def solve():\n    return '{m.__dict__}'.format_map({'m': math})\n", "attribute 'format_map'"),
        ("def solve():\n    return str.format('{0.__class__}', 1)\n", "attribute 'format'"),
        ("def solve():\n    return f'{(1).__class__}'\n", "attribute '__"),
        ("def compute():\n    return 1\n", "does not define solve()"),
        ("def solve():\n    return 1 +\n", "syntax error"),
    ],
)
def test_sandbox_rejects_before_running(source, fragment):
    result = sandbox.run_program(source)
    assert result.status == sandbox.STATUS_STATIC_REJECTED
    assert fragment in result.error


def test_sandbox_stops_a_runaway_loop_and_reports_it():
    result = sandbox.run_program("def solve():\n    while True:\n        pass\n", timeout_seconds=5)
    assert result.status == sandbox.STATUS_RUNTIME_ERROR
    assert "executed lines" in result.error


def test_sandbox_rejects_non_numeric_and_non_finite_returns():
    text = sandbox.run_program("def solve():\n    return None\n")
    assert text.status == sandbox.STATUS_BAD_RETURN
    nan = sandbox.run_program("def solve():\n    return float('nan')\n")
    assert nan.status == sandbox.STATUS_BAD_RETURN
    div = sandbox.run_program("def solve():\n    return 1 / 0\n")
    assert div.status == sandbox.STATUS_RUNTIME_ERROR
    assert "ZeroDivisionError" in div.error


def test_sandbox_surfaces_module_level_missing_list():
    result = sandbox.run_program("missing = ['weight']\ndef solve():\n    return 1\n")
    assert result.status == sandbox.STATUS_COMPUTED
    assert result.missing == ("weight",)


def test_wrapped_script_keeps_its_missing_list():
    # Wrapping a bare script into solve() must not hide its abstention.
    result = sandbox.run_program("missing = ['weight']\nx = 1\n")
    assert result.status == sandbox.STATUS_COMPUTED
    assert result.normalized == "wrapped_script_returning_x"
    assert result.missing == ("weight",)
    # `global` stays forbidden for any other name.
    other = sandbox.run_program("def solve():\n    global y\n    y = 1\n    return y\n")
    assert other.status == sandbox.STATUS_STATIC_REJECTED


def test_duration_tuple_is_normalised_through_whole_days():
    fractional = sandbox.run_program("def solve():\n    return (4.9, 2.6)\n")
    assert fractional.answer == "(5 weeks, 2 days)"
    overflow = sandbox.run_program("def solve():\n    return (3, 10)\n")
    assert overflow.answer == "(4 weeks, 3 days)"


def test_sandbox_runtime_cannot_reach_forbidden_builtins_by_alias():
    # The static pass catches the names; the runtime allow-list is the second
    # wall, so a name that slips the static check still has nothing to call.
    result = sandbox.run_program("def solve():\n    return len(dir())\n")
    assert result.status == sandbox.STATUS_RUNTIME_ERROR
    assert "NameError" in result.error


# --- execute_method ---------------------------------------------------------


def test_execute_method_runs_the_program_and_scores_it(monkeypatch):
    prompts = []

    def fake_call_model(**kwargs):
        prompts.append(kwargs)
        return CRCL_PROGRAM

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    result = execute_method(client=object(), model="demo", row=_row(), args=_args(), icl_examples=None)

    assert len(prompts) == 1
    assert prompts[0]["temperature"] == 0.0
    assert prompts[0]["max_tokens"] == 1024
    assert "Relevant entities" not in prompts[0]["prompt"]
    assert "Calculator:" not in prompts[0]["prompt"]

    assert result.metadata["tool_status"] == "computed"
    assert result.metadata["selection_source"] == "tool_computed"
    assert result.metadata["entity_mode"] == "none"
    assert result.metadata["llm_call_count"] == 1
    assert result.metadata["abstained"] is False
    assert result.metadata["program_answer_kind"] == "number"
    assert result.metadata["formulate_calculation"].startswith("creatinine clearance")
    assert "140 - age" in result.metadata["formulate_formula_text"]
    assert "def solve" in result.metadata["tool_rationale"]
    assert float(result.normalized_prediction) == pytest.approx(CRCL_EXPECTED, rel=1e-6)


def test_execute_method_handles_a_date_output_instead_of_abstaining(monkeypatch):
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: (
            "```python\n# Calculation: estimated due date\n"
            "from datetime import date, timedelta\n"
            "def solve():\n    return date(2010, 3, 2) + timedelta(days=280)\n```"
        ),
    )
    result = execute_method(
        client=object(),
        model="demo",
        row=_row(output_type="date", calculator_name="Estimated Due Date"),
        args=_args(),
        icl_examples=None,
    )
    assert result.metadata["tool_status"] == "computed"
    assert result.metadata["program_answer_kind"] == "date"
    assert result.normalized_prediction == "2010-12-07"


def test_execute_method_abstains_when_no_program_comes_back(monkeypatch):
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", lambda **kwargs: "I cannot help.")
    result = execute_method(client=object(), model="demo", row=_row(), args=_args(), icl_examples=None)
    assert result.metadata["tool_status"] == sandbox.STATUS_NO_PROGRAM
    assert result.metadata["abstained"] is True
    assert result.metadata["formulate_schema_valid"] is False
    assert result.normalized_prediction == ""


def test_execute_method_abstains_when_the_sandbox_rejects(monkeypatch):
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: "```python\nimport os\ndef solve():\n    return 1\n```",
    )
    result = execute_method(client=object(), model="demo", row=_row(), args=_args(), icl_examples=None)
    assert result.metadata["tool_status"] == sandbox.STATUS_STATIC_REJECTED
    assert result.metadata["abstained"] is True
    assert "import of 'os'" in result.metadata["tool_error"]


def test_integer_output_type_rounds_like_other_tool_arms(monkeypatch):
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: "```python\ndef solve():\n    return 2 + 1 + 0\n```",
    )
    result = execute_method(
        client=object(), model="demo", row=_row(output_type="integer"), args=_args(), icl_examples=None
    )
    assert result.metadata["tool_status"] == "computed"
    assert result.normalized_prediction == "3"


def test_unit_aware_flag_reaches_the_prompt(monkeypatch):
    prompts = []

    def fake_call_model(**kwargs):
        prompts.append(kwargs["prompt"])
        return CRCL_PROGRAM

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    execute_method(
        client=object(), model="demo", row=_row(), args=_args(unit_aware_extraction=True), icl_examples=None
    )
    assert "albumin_g_l" in prompts[0]


# --- normalization: script-shaped programs from small models ----------------


def test_bare_script_with_module_level_return_is_wrapped():
    src = "sodium = 142\npotassium = 3.6\nmissing = []\n\ndelta = sodium - potassium\nreturn delta\n"
    result = sandbox.run_program(src)
    assert result.status == sandbox.STATUS_COMPUTED
    assert result.answer == "138.4"
    assert result.normalized == "wrapped_module_return"


def test_solve_plus_module_level_call_and_return_is_wrapped_whole():
    src = (
        "height_cm = 165\nweight_kg = 52\n\n"
        "def solve():\n    return math.sqrt((height_cm * weight_kg) / 3600)\n\n"
        "answer = solve()\nreturn answer\n"
    )
    result = sandbox.run_program(src)
    assert result.status == sandbox.STATUS_COMPUTED
    assert float(result.answer) == pytest.approx((165 * 52 / 3600) ** 0.5, rel=1e-6)
    assert result.normalized == "wrapped_module_return"


def test_bare_script_without_return_returns_its_last_assignment():
    src = "weight = 70\nheight_m = 1.75\nbmi = weight / height_m ** 2\n"
    result = sandbox.run_program(src)
    assert result.status == sandbox.STATUS_COMPUTED
    assert float(result.answer) == pytest.approx(70 / 1.75**2, rel=1e-6)
    assert result.normalized == "wrapped_script_returning_bmi"


def test_math_date_and_timedelta_are_bound_without_an_import():
    result = sandbox.run_program("LMP = date(2007, 5, 25)\n\ndef solve():\n    return LMP + timedelta(days=14)\n")
    assert result.status == sandbox.STATUS_COMPUTED
    assert result.answer == "06/08/2007"
    assert result.normalized == ""
    result = sandbox.run_program("def solve():\n    return math.sqrt(16)\n")
    assert result.answer == "4"


def test_well_formed_program_is_left_untouched():
    result = sandbox.run_program(sandbox.extract_program_source(CRCL_PROGRAM))
    assert result.normalized == ""
    assert float(result.answer) == pytest.approx(CRCL_EXPECTED, rel=1e-6)


def test_normalization_is_reported_in_metadata(monkeypatch):
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: "```python\nweight = 60\nheight_m = 1.6\nbmi = weight / height_m ** 2\nreturn bmi\n```",
    )
    result = execute_method(client=object(), model="demo", row=_row(), args=_args(), icl_examples=None)
    assert result.metadata["tool_status"] == "computed"
    assert result.metadata["program_normalized"] == "wrapped_module_return"


def test_open_book_program_prompt_carries_formula_and_entities():
    from run_medcalc_bench_free_text import build_program_solve_prompt, get_formula

    formula = get_formula("Creatinine Clearance (Cockcroft-Gault Equation)")
    assert formula
    prompt = build_program_solve_prompt(
        case_text="A 70-year-old man, 80 kg, creatinine 1.2 mg/dL.",
        question="What is the creatinine clearance?",
        max_case_words=250,
        open_book_formula=formula,
        open_book_calculator="Creatinine Clearance (Cockcroft-Gault Equation)",
        relevant_entities="age: 70\nweight: 80 kg\ncreatinine: 1.2 mg/dL",
    )
    assert "Calculator: Creatinine Clearance (Cockcroft-Gault Equation)" in prompt
    assert formula.splitlines()[0] in prompt
    assert "Relevant entities" in prompt
    assert "as given above" in prompt
    assert "recall its formula" not in prompt
    assert "def solve():" in prompt


def test_blind_program_prompt_is_unchanged_by_open_book_defaults():
    from run_medcalc_bench_free_text import build_program_solve_prompt

    prompt = build_program_solve_prompt(
        case_text="note", question="q", max_case_words=250,
    )
    assert "Calculator:" not in prompt
    assert "Relevant entities" not in prompt
    assert "recall its formula" in prompt


def test_python_hint_is_generic_and_off_by_default():
    from run_medcalc_bench_free_text import build_program_solve_prompt

    plain = build_program_solve_prompt(case_text="n", question="q", max_case_words=250)
    hinted = build_program_solve_prompt(
        case_text="n", question="q", max_case_words=250, python_hint=True
    )
    assert "valid Python identifier" not in plain
    assert "month/day/year" in hinted
    assert "valid Python identifier" in hinted
    # The hint must carry no clinical content: no calculator, formula or unit.
    added = hinted.replace(plain.split("Only math")[0], "")
    for word in ("formula", "mg/dL", "anion", "QTc", "weight"):
        assert word not in added


def test_print_does_not_kill_a_correct_program():
    from program_sandbox import run_program

    result = run_program(
        "def solve():\n"
        "    bmi = 70 / (1.75 ** 2)\n"
        "    print('bmi is', bmi)\n"
        "    return bmi\n"
    )
    assert result.status == "computed"
    assert result.numeric_answer is not None
    assert round(result.numeric_answer, 1) == 22.9


# --- repair and vote --------------------------------------------------------


def test_repair_hands_the_sandbox_error_back_without_clinical_content(monkeypatch):
    prompts = []
    broken = "```python\ndef solve():\n    return (140 - age) * weight / (72 * creatinine)\n```"

    def fake_call_model(**kwargs):
        prompts.append(kwargs["prompt"])
        return broken if len(prompts) == 1 else CRCL_PROGRAM

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    result = execute_method(
        client=object(), model="demo", row=_row(),
        args=_args(program_repair_attempts=1), icl_examples=None,
    )
    assert len(prompts) == 2
    assert "NameError" in prompts[1]
    assert "Error from the sandbox" in prompts[1]
    added = prompts[1][len(prompts[0]):].replace(broken, "")
    for leak in ("Relevant entities", "Calculator:", "140 - age", "Cockcroft", "creatinine"):
        assert leak not in added
    assert result.metadata["tool_status"] == "computed"
    assert result.metadata["llm_call_count"] == 2
    assert result.metadata["formulate_repair_attempts_used"] == 1
    assert result.metadata["retry_invoked"] is True
    assert float(result.normalized_prediction) == pytest.approx(CRCL_EXPECTED, rel=1e-6)


def test_repair_is_off_by_default_and_a_working_program_is_not_repaired(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "run_medcalc_bench_free_text.call_model",
        lambda **kwargs: calls.append(1) or CRCL_PROGRAM,
    )
    result = execute_method(
        client=object(), model="demo", row=_row(),
        args=_args(program_repair_attempts=2), icl_examples=None,
    )
    assert len(calls) == 1
    assert result.metadata["formulate_repair_attempts_used"] == 0
    result = execute_method(client=object(), model="demo", row=_row(), args=_args(), icl_examples=None)
    assert result.metadata["program_repair_attempts"] == 0
    assert result.metadata["program_votes"] == 1


def test_repair_combines_with_open_book_e4r_keeps_formula_and_retries_once(monkeypatch):
    """Issue #171 (E4R): the repair turn is arm-agnostic, so --program-open-book and
    --program-repair-attempts should compose with no extra wiring. The first prompt is
    open-book (formula and entities present); the repair turn only appends the broken
    program and the sandbox error, same as the blind case, without re-adding clinical
    content that is not already in prompt[0]."""
    prompts = []
    broken = "```python\ndef solve():\n    return (140 - age) * weight / (72 * creatinine)\n```"

    def fake_call_model(**kwargs):
        prompts.append(kwargs["prompt"])
        return broken if len(prompts) == 1 else CRCL_PROGRAM

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    result = execute_method(
        client=object(), model="demo", row=_row(),
        args=_args(program_open_book=True, program_repair_attempts=1), icl_examples=None,
    )
    assert len(prompts) == 2
    assert "Calculator:" in prompts[0] and "Relevant entities" in prompts[0]
    assert "NameError" in prompts[1]
    assert "Error from the sandbox" in prompts[1]
    added = prompts[1][len(prompts[0]):].replace(broken, "")
    for leak in ("Relevant entities", "Calculator:", "140 - age", "Cockcroft", "creatinine"):
        assert leak not in added
    assert result.metadata["tool_status"] == "computed"
    assert result.metadata["program_open_book"] is True
    assert result.metadata["program_formula_given"] is True
    assert result.metadata["program_entities_given"] is True
    assert result.metadata["retry_invoked"] is True
    assert result.metadata["formulate_repair_attempts_used"] == 1
    assert float(result.normalized_prediction) == pytest.approx(CRCL_EXPECTED, rel=1e-6)


def test_votes_take_the_majority_answer(monkeypatch):
    wrong = "```python\ndef solve():\n    return 1.0\n```"
    replies = iter([wrong, CRCL_PROGRAM, CRCL_PROGRAM])
    temps = []

    def fake_call_model(**kwargs):
        temps.append(kwargs["temperature"])
        return next(replies)

    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", fake_call_model)
    result = execute_method(
        client=object(), model="demo", row=_row(),
        args=_args(program_votes=3, candidate_temperature=0.7), icl_examples=None,
    )
    assert temps == [0.7, 0.7, 0.7]
    assert result.metadata["llm_call_count"] == 3
    assert result.metadata["selection_source"] == "candidate_consensus"
    assert result.metadata["candidate_parse_count"] == 3
    assert float(result.normalized_prediction) == pytest.approx(CRCL_EXPECTED, rel=1e-6)
    # The stored program is the one behind the winning answer, not the first
    # one that computed.
    assert "return 1.0" not in result.metadata["tool_rationale"]
    assert "1.0" != result.metadata["tool_answer"]


def test_votes_abstain_when_no_program_computes(monkeypatch):
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model", lambda **kwargs: "no code here")
    result = execute_method(
        client=object(), model="demo", row=_row(),
        args=_args(program_votes=3), icl_examples=None,
    )
    assert result.metadata["abstained"] is True
    assert result.metadata["selection_source"] == "tool_abstained"
    assert result.metadata["candidate_parse_count"] == 0
