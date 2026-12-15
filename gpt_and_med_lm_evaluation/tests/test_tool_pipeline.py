"""Regression tests for the VariableBag/tool_calculators fixes from #49's
audit. Each of these reproduces a real defect found against the 440-case
tool-supported subset -- see analysis/audit_variable_matching.py and the
commit history on branch audit/variablebag-collisions for the ground-truth
derivation of each expected number.
"""
from pathlib import Path
import sys

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from tool_calculators import (
    VariableBag,
    compute_tool_answer,
    variables_from_relevant_entities,
)


def _vars(**entities):
    out = []
    for name, value in entities.items():
        out.append({"name": name.replace("_", " "), "value": str(value), "unit": ""})
    return out


# --- variables_from_relevant_entities -------------------------------------

def test_variables_from_relevant_entities_bool_shape():
    raw = "{'DVT': True, 'Malignancy': False}"
    result = variables_from_relevant_entities(raw)
    by_name = {v["name"]: v for v in result}
    assert by_name["DVT"]["value"] == "true"
    assert by_name["Malignancy"]["value"] == "false"


def test_variables_from_relevant_entities_value_unit_pair_shape():
    raw = "{'age': [59, 'years'], 'creatinine': [0.8, 'mg/dL']}"
    result = variables_from_relevant_entities(raw)
    by_name = {v["name"]: v for v in result}
    assert by_name["age"] == {"name": "age", "value": "59", "unit": "years"}
    assert by_name["creatinine"] == {"name": "creatinine", "value": "0.8", "unit": "mg/dL"}


def test_variables_from_relevant_entities_str_shape():
    raw = "{'sex': 'Male'}"
    result = variables_from_relevant_entities(raw)
    assert result == [{"name": "sex", "value": "Male", "unit": ""}]


# --- sex/female flag (_crcl, _free_water_deficit) --------------------------

def test_crcl_applies_female_multiplier_from_sex_key():
    # Real dataset key is "sex" with value "Male"/"Female", never "female" --
    # the old vars.flag("female", "sex female") never matched it at all.
    variables = [
        {"name": "sex", "value": "Female", "unit": ""},
        {"name": "age", "value": "50", "unit": "years"},
        {"name": "weight", "value": "60", "unit": "kg"},
        {"name": "height", "value": "165", "unit": "cm"},
        {"name": "creatinine", "value": "1.0", "unit": "mg/dL"},
    ]
    result = compute_tool_answer("Creatinine Clearance (Cockcroft-Gault)", {"variables": variables})
    assert result.variables_used["gender_coefficient"] == 0.85


def test_crcl_male_gets_no_multiplier():
    variables = [
        {"name": "sex", "value": "Male", "unit": ""},
        {"name": "age", "value": "50", "unit": "years"},
        {"name": "weight", "value": "60", "unit": "kg"},
        {"name": "height", "value": "165", "unit": "cm"},
        {"name": "creatinine", "value": "1.0", "unit": "mg/dL"},
    ]
    result = compute_tool_answer("Creatinine Clearance (Cockcroft-Gault)", {"variables": variables})
    assert result.variables_used["gender_coefficient"] == 1.0


# --- FENa urine-vs-serum collision ------------------------------------------

def test_fena_does_not_confuse_urine_and_serum_values_regardless_of_order():
    # "creatinine" is a substring of "urine creatinine", so when the plain
    # serum entity appears earlier than "Urine creatinine" in the row, the
    # old fuzzy-only number() bound the wrong value. number_exact() (tried
    # first in _fena) must resolve this independent of entity order.
    variables = [
        {"name": "creatinine", "value": "0.5", "unit": "mg/dL"},
        {"name": "Urine sodium", "value": "74.0", "unit": "mmol/L"},
        {"name": "Urine creatinine", "value": "65.0", "unit": "mg/dL"},
        {"name": "Sodium", "value": "115.0", "unit": "mmol/L"},
    ]
    bag = VariableBag(variables)
    assert bag.number_exact("urine creatinine") == 65.0
    assert bag.number_exact("urine sodium", "urine na") == 74.0


def test_fena_keeps_zero_exact_value_and_converts_creatinine_units():
    variables = [
        {"name": "Urine sodium", "value": "0", "unit": "mmol/L"},
        {"name": "Urine creatinine", "value": "884", "unit": "µmol/L"},
        {"name": "Serum creatinine", "value": "1.0", "unit": "mg/dL"},
        {"name": "Serum sodium", "value": "140", "unit": "mmol/L"},
    ]
    result = compute_tool_answer("Fractional Excretion of Sodium (FENa)", {"variables": variables})
    assert result.answer == "0"
    assert result.variables_used["urine_sodium"] == 0.0
    assert result.variables_used["urine_creatinine"] == 10.0


def test_fena_prefers_exact_urine_creatinine_over_plain_creatinine():
    variables = [
        {"name": "creatinine", "value": "1.98", "unit": "mg/dL"},
        {"name": "Urine creatinine", "value": "111.12", "unit": "mg/dL"},
        {"name": "Urine sodium", "value": "74.0", "unit": "mmol/L"},
        {"name": "Sodium", "value": "115.0", "unit": "mmol/L"},
    ]
    result = compute_tool_answer("Fractional Excretion of Sodium (FENa)", {"variables": variables})
    assert result.variables_used["urine_creatinine"] == 111.12


def test_qtc_does_not_use_plain_rr_as_r_r_interval():
    variables = [
        {"name": "QT", "value": "400", "unit": "ms"},
        {"name": "RR", "value": "20", "unit": "bpm"},
        {"name": "heart rate", "value": "60", "unit": "bpm"},
    ]
    result = compute_tool_answer("QTc Bazett Calculator", {"variables": variables})
    # The respiratory-rate-like RR entity must be ignored; HR=60 implies
    # RR=1 second and therefore leaves Bazett QTc at 400 ms.
    assert result.answer == "400"


def test_qtc_rejects_unitless_respiratory_rr_as_seconds():
    variables = [
        {"name": "QT", "value": "400", "unit": "ms"},
        {"name": "RR", "value": "20", "unit": ""},
    ]
    try:
        compute_tool_answer("QTc Bazett Calculator", {"variables": variables})
    except ValueError as exc:
        assert "missing variables" in str(exc)
    else:
        raise AssertionError("unitless RR must not be treated as an R-R interval")


def test_qtc_accepts_exact_rr_interval_in_ms():
    variables = [
        {"name": "QT", "value": "400", "unit": "ms"},
        {"name": "RR interval", "value": "1000", "unit": "ms"},
    ]
    result = compute_tool_answer("QTc Bazett Calculator", {"variables": variables})
    assert result.answer == "400"


def test_qtc_resolves_heart_rate_from_a_real_dataset_phrasing():
    # Regression: an earlier version of the RR/respiratory-rate collision fix
    # made heart-rate lookup exact-name-only ("heart rate"/"hr"), which
    # doesn't match the real dataset's actual key -- "Heart Rate or Pulse" --
    # and broke every QTc case with no separately-named RR entity (all 4 QTc
    # calculators, 80/440 cases in the #48 gold-solver audit).
    variables = [
        {"name": "QT Interval", "value": "402", "unit": "msec"},
        {"name": "Heart Rate or Pulse", "value": "158", "unit": "beats per minute"},
    ]
    result = compute_tool_answer("QTc Bazett Calculator", {"variables": variables})
    assert result.status == "computed"
    # Pin the number too, not just that a result exists -- catches a silent
    # wrong-value bind (e.g. a future regression back to exact-only) that
    # `status == "computed"` alone would miss.
    assert result.answer == "652.3"


# --- Delta Gap / Delta Ratio compute AG from raw labs -----------------------

def test_delta_gap_computes_anion_gap_from_raw_labs():
    # Real data never supplies a precomputed "anion gap" entity.
    variables = [
        {"name": "Chloride", "value": "108.0", "unit": "mEq/L"},
        {"name": "Bicarbonate", "value": "4.6", "unit": "mEq/L"},
        {"name": "Sodium", "value": "139.0", "unit": "mEq/L"},
    ]
    result = compute_tool_answer("Delta Gap", {"variables": variables})
    # AG = 139 - (108 + 4.6) = 26.4; delta gap = 26.4 - 12 = 14.4
    assert result.answer == "14.4"


def test_albumin_corrected_delta_gap_uses_corrected_anion_gap():
    variables = [
        {"name": "Chloride", "value": "87.0", "unit": "mmol/L"},
        {"name": "Bicarbonate", "value": "28.0", "unit": "mmol/L"},
        {"name": "Sodium", "value": "125.0", "unit": "mmol/L"},
        {"name": "Albumin", "value": "3.7", "unit": "g/dL"},
    ]
    result = compute_tool_answer("Albumin Corrected Delta Gap", {"variables": variables})
    # AG = 125 - (87+28) = 10; corrected = 10 + 2.5*(4-3.7) = 10.75; -12 = -1.25
    assert result.answer == "-1.25"


# --- Date calculators --------------------------------------------------------

def test_estimated_date_of_conception_adds_14_days():
    variables = [{"name": "Last menstrual date", "value": "01/12/2006", "unit": ""}]
    result = compute_tool_answer("Estimated Date of Conception", {"variables": variables})
    assert result.answer == "01/26/2006"


def test_date_calculators_accept_annotated_date_values():
    variables = [{"name": "Last menstrual date", "value": "01/12/2006 (MM/DD/YYYY)", "unit": ""}]
    result = compute_tool_answer("Estimated Date of Conception", {"variables": variables})
    assert result.answer == "01/26/2006"


def test_estimated_due_date_uses_naegele_rule_with_cycle_length():
    variables = [
        {"name": "cycle length", "value": "22", "unit": ""},
        {"name": "Last menstrual date", "value": "12/11/2013", "unit": ""},
    ]
    result = compute_tool_answer("Estimated Due Date", {"variables": variables})
    assert result.answer == "09/11/2014"


def test_estimated_gestational_age_does_not_confuse_current_and_lmp_dates():
    # "Current Date" and "Last menstrual date" both contain the substring
    # "date", so a bare vars.text("date", ...) query is ambiguous between
    # them -- the exact "last menstrual date" alias must be tried first.
    variables = [
        {"name": "Current Date", "value": "03/29/2020", "unit": ""},
        {"name": "Last menstrual date", "value": "03/23/2020", "unit": ""},
    ]
    result = compute_tool_answer("Estimated Gestational Age", {"variables": variables})
    assert result.answer == "(0 weeks, 6 days)"


# --- Unit conversions ---------------------------------------------------------

def test_bmi_converts_height_in_meters_to_centimeters():
    variables = [
        {"name": "weight", "value": "48.9", "unit": "kg"},
        {"name": "height", "value": "1.56", "unit": "m"},
    ]
    result = compute_tool_answer("Body Mass Index (BMI)", {"variables": variables})
    assert result.answer == "20.09"


def test_crcl_converts_creatinine_from_micromol_per_liter():
    variables = [
        {"name": "sex", "value": "Female", "unit": ""},
        {"name": "age", "value": "62", "unit": "years"},
        {"name": "weight", "value": "72.0", "unit": "kg"},
        {"name": "height", "value": "1.6", "unit": "m"},
        {"name": "creatinine", "value": "85.0", "unit": "µmol/L"},
    ]
    result = compute_tool_answer("Creatinine Clearance (Cockcroft-Gault)", {"variables": variables})
    assert result.answer == "57.68"


def test_free_water_deficit_converts_weight_from_pounds():
    variables = [
        {"name": "age", "value": "23", "unit": "years"},
        {"name": "weight", "value": "142.0", "unit": "lbs"},
        {"name": "sex", "value": "Male", "unit": ""},
        {"name": "Sodium", "value": "137.0", "unit": "mmol/L"},
    ]
    result = compute_tool_answer("Free Water Deficit", {"variables": variables})
    assert result.answer == "-0.83"


def test_calcium_correction_converts_albumin_and_calcium_units():
    variables = [
        {"name": "Albumin", "value": "28.0", "unit": "g/L"},
        {"name": "Calcium", "value": "2.26", "unit": "mmol/L"},
    ]
    result = compute_tool_answer("Corrected Calcium", {"variables": variables})
    # Calcium 2.26 mmol/L -> 9.04 mg/dL; Albumin 28 g/L -> 2.8 g/dL
    # corrected = 9.04 + 0.8*(4-2.8) = 9.04 + 0.96 = 10.0
    assert result.answer == "10"


# --- Free Water Deficit age brackets -------------------------------------

def test_free_water_deficit_child_uses_adult_male_factor_regardless_of_sex():
    variables = [
        {"name": "age", "value": "17", "unit": "years"},
        {"name": "weight", "value": "47.0", "unit": "kg"},
        {"name": "sex", "value": "Female", "unit": ""},
        {"name": "Sodium", "value": "139.0", "unit": "mmol/L"},
    ]
    result = compute_tool_answer("Free Water Deficit", {"variables": variables})
    assert result.variables_used == {
        "weight_kg": 47.0, "sodium": 139.0, "age": 17.0, "tbw_factor": 0.6,
    }


def test_free_water_deficit_elderly_female_uses_045_factor():
    variables = [
        {"name": "age", "value": "72", "unit": "years"},
        {"name": "weight", "value": "62.0", "unit": "kg"},
        {"name": "sex", "value": "Female", "unit": ""},
        {"name": "Sodium", "value": "144.0", "unit": "mEq/L"},
    ]
    result = compute_tool_answer("Free Water Deficit", {"variables": variables})
    assert result.answer == "0.8"


# --- Sodium correction constant ---------------------------------------------

def test_sodium_correction_uses_hiller_0024_constant():
    variables = [
        {"name": "Glucose", "value": "1010.0", "unit": "mg/dL"},
        {"name": "Sodium", "value": "116.0", "unit": "mEq/L"},
    ]
    result = compute_tool_answer("Sodium Correction for Hyperglycemia", {"variables": variables})
    assert result.answer == "137.84"
