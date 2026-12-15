"""Placebo formula modes (issue #42): render_formula, the runner flag and the per-row provenance.

These tests are a gate, not evidence: they pin that every mode returns a real, non-empty formula for all 55
benchmark calculators, that sibling_wrong can never return the target's own (or an identical) formula, and that the
default path (mode correct) leaves every existing prompt, and so every prompt hash, unchanged."""
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import calculator_formulas as cf
import run_medcalc_bench_free_text as harness

NAMES = sorted(cf.calculator_categories())
PLACEBO = [m for m in cf.FORMULA_MODES if m != "correct"]


def test_there_are_55_calculators_in_seven_categories():
    assert len(NAMES) == 55
    assert set(cf.calculator_categories().values()) == {
        "lab test", "physical", "risk", "severity", "date", "diagnosis", "dosage"}
    assert all(name in cf.CALCULATOR_FORMULAS for name in NAMES)


def test_correct_mode_is_exactly_get_formula():
    for name in NAMES:
        text, prov = cf.render_formula(name, "correct")
        assert text == cf.get_formula(name) and prov["formula_source_calculator"] == name


@pytest.mark.parametrize("mode", cf.FORMULA_MODES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_mode_is_non_empty_for_every_calculator(mode, seed):
    for name in NAMES:
        assert cf.render_formula(name, mode, seed)[0].strip(), (name, mode, seed)


@pytest.mark.parametrize("seed", [0, 1, 2, 7])
def test_sibling_wrong_is_never_the_targets_own_or_an_identical_formula(seed):
    cats = cf.calculator_categories()
    for name in NAMES:
        text, prov = cf.render_formula(name, "sibling_wrong", seed)
        source = prov["formula_source_calculator"]
        assert source != name and text != cf.CALCULATOR_FORMULAS[name]
        assert cats[source] == cats[name]
        assert text == cf.CALCULATOR_FORMULAS[source]


def test_sibling_mapping_uses_each_formula_once_and_flags_the_forced_dosage_pair():
    mapping = cf.sibling_mapping(0)
    sources = [v["source"] for v in mapping.values()]
    assert len(sources) == len(set(sources)) == 55          # a derangement within every category
    forced = {t for t, v in mapping.items() if v["forced"]}
    assert forced == {"Morphine Milligram Equivalents (MME) Calculator", "Steroid Conversion Calculator"}
    assert mapping["Steroid Conversion Calculator"]["source"] == "Morphine Milligram Equivalents (MME) Calculator"


def test_sibling_mapping_is_deterministic_and_changes_with_the_seed():
    assert cf.sibling_mapping(3) == cf.sibling_mapping(3)
    a, b = cf.sibling_mapping(0), cf.sibling_mapping(1)
    assert sum(a[n]["source"] != b[n]["source"] for n in NAMES) >= 30


def test_unrelated_fluent_is_another_category_and_length_matched():
    cats = cf.calculator_categories()
    for name in NAMES:
        text, prov = cf.render_formula(name, "unrelated_fluent", 0)
        source = prov["formula_source_calculator"]
        assert cats[source] != cats[name] and text == cf.CALCULATOR_FORMULAS[source]
        own = cf._word_count(cf.CALCULATOR_FORMULAS[name])
        assert abs(cf._word_count(text) - own) <= max(5, round(cf.UNRELATED_TOLERANCE * own)) or \
            text == cf.CALCULATOR_FORMULAS[cf._unrelated_source(name, 0)]


def test_name_obfuscated_scrubs_the_name_and_keeps_the_formula_body():
    changed = 0
    for name in NAMES:
        text, prov = cf.render_formula(name, "name_obfuscated")
        if prov["formula_name_tokens_replaced"]:
            changed += 1
            assert cf.OBFUSCATION_LABEL in text
            remaining = text.replace(cf.OBFUSCATION_LABEL, "")
            for token in cf.NAME_TOKENS[name]:
                if len(token.replace("-", " ").split()) == 1:    # a single acronym or eponym leaves no trace
                    assert not re.search(r"(?<![A-Za-z0-9])" + re.escape(token) + r"(?![A-Za-z0-9])", remaining), (name, token)
        else:
            assert text == cf.get_formula(name)
    assert changed == 54                    # only Steroid Conversion has no name token in its formula
    assert cf.render_formula("Anion Gap", "name_obfuscated")[0] == "SCORE X (mEq/L) = Na − (Cl + HCO3). Normal range 8–12 mEq/L."
    # an acronym is matched exactly: ordinary words survive ("heart" in a formula is not the HEART score)
    text, _ = cf._scrub_name("HEART Score uses heart rate", ("HEART",))
    assert text == "SCORE X Score uses heart rate"
    text, _ = cf._scrub_name("Glasgow Blatchford", ("Glasgow-Blatchford", "Glasgow", "Blatchford"))
    assert text == "SCORE X"


def test_shuffled_tokens_keeps_the_multiset_but_not_the_order():
    differs = 0
    for name in NAMES:
        text, _ = cf.render_formula(name, "shuffled_tokens", 0)
        own = cf.get_formula(name)
        assert sorted(text.split()) == sorted(own.split())
        differs += text != own
    assert differs >= 54


def test_provenance_matches_the_rendered_text():
    for mode in cf.FORMULA_MODES:
        text, prov = cf.render_formula("Child-Pugh Score", mode, 4)
        assert prov["formula_mode"] == mode and prov["formula_mapping_seed"] == 4
        assert prov["formula_text_hash"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert prov["formula_word_count"] == len(text.split())


def test_unknown_mode_and_non_benchmark_calculator_are_refused():
    with pytest.raises(ValueError):
        cf.render_formula("Child-Pugh Score", "made_up")
    with pytest.raises(ValueError):
        cf.render_formula("Some RiskCalcs Score", "sibling_wrong")
    assert cf.render_formula("Some RiskCalcs Score", "correct")[0] == ""   # no table entry, no formula block


# --- the runner ----------------------------------------------------------------------------------------------------
QUESTION = "What is the patient's Child-Pugh score?"
NOTE = "A 60-year-old man with cirrhosis, bilirubin 2.5 mg/dL, albumin 3.0 g/dL, INR 1.8."


def _args(**overrides):
    base = dict(method="medcalc_open_book", max_case_words=250, retry_attempts=1, retry_delay=0,
                max_tokens=64, suppress_formula=False, entity_mode="gold", icl_example_id=None, icl_seed=42,
                one_shot_case_words=120)
    base.update(overrides)
    return SimpleNamespace(**base)


def _row():
    return {"id": "r1", "case_text": NOTE, "question": QUESTION, "output_type": "integer",
            "relevant_entities": "{'bilirubin': [2.5, 'mg/dL']}", "calculator_name": "Child-Pugh Score",
            "category": "severity"}


def _run(monkeypatch, **overrides):
    seen = []
    monkeypatch.setattr("run_medcalc_bench_free_text.call_model",
                        lambda **kw: seen.append(kw) or "Reasoning...\nFinal answer: 7")
    result = harness.execute_method(client=object(), model="demo", row=_row(), args=_args(**overrides),
                                    icl_examples=None)
    return seen[0]["prompt"], result


def test_default_prompt_is_unchanged_by_the_new_flag(monkeypatch):
    prompt, result = _run(monkeypatch)
    legacy = harness.build_open_book_prompt(
        case_text=NOTE, question=QUESTION, output_type="integer",
        relevant_entities="{'bilirubin': [2.5, 'mg/dL']}", max_case_words=250, calculator_name="Child-Pugh Score")
    assert prompt == legacy
    assert result.metadata["primary_prompt_hash"] == harness.stable_text_hash(legacy)
    assert result.metadata["formula_mode"] == "correct"


@pytest.mark.parametrize("mode", PLACEBO)
def test_each_placebo_prompt_carries_its_formula_and_the_unchanged_question(monkeypatch, mode):
    prompt, result = _run(monkeypatch, formula_mode=mode, formula_mapping_seed=0)
    text, prov = cf.render_formula("Child-Pugh Score", mode, 0)
    assert f"Calculator formula:\n{text}\n\n" in prompt and QUESTION in prompt and NOTE in prompt
    base, _ = _run(monkeypatch)
    assert prompt != base and result.metadata["primary_prompt_hash"] != harness.stable_text_hash(base)
    for column in harness.FORMULA_PROVENANCE_COLUMNS:
        assert result.metadata[column] == prov[column]
    assert result.metadata["formula_mode"] == mode


def test_suppressed_formula_is_recorded_as_none(monkeypatch):
    prompt, result = _run(monkeypatch, suppress_formula=True)
    assert "Calculator formula" not in prompt
    assert result.metadata["formula_mode"] == "none" and result.metadata["formula_word_count"] == 0


def test_formula_mode_is_refused_outside_open_book_and_with_suppression():
    harness.validate_formula_mode(_args())                                           # default: fine
    harness.validate_formula_mode(_args(formula_mode="sibling_wrong"))               # open book: fine
    with pytest.raises(SystemExit):
        harness.validate_formula_mode(_args(method="zero_shot_cot", formula_mode="sibling_wrong"))
    with pytest.raises(SystemExit):
        harness.validate_formula_mode(_args(formula_mode="sibling_wrong", suppress_formula=True))


def test_parse_args_has_the_two_flags_with_safe_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run", "--method", "medcalc_open_book"])
    args = harness.parse_args()
    assert args.formula_mode == "correct" and args.formula_mapping_seed == 0
    monkeypatch.setattr(sys, "argv", ["run", "--method", "medcalc_open_book", "--formula-mode", "sibling_wrong",
                                      "--formula-mapping-seed", "3"])
    args = harness.parse_args()
    assert args.formula_mode == "sibling_wrong" and args.formula_mapping_seed == 3
