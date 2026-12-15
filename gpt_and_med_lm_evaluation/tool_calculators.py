"""Deterministic calculator execution for BODHI variable-extraction runs."""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Callable, Iterable, Optional

from calculator_formulas import canonical_formula_name, normalize_calculator_name

# The single literal every successful ToolComputation uses for `status`.
# Shared so callers computing a "tool computed" rate never drift from what
# a successful computation actually reports.
TOOL_STATUS_COMPUTED = "computed"


@dataclass
class ToolComputation:
    answer: str
    status: str
    rationale: str
    variables_used: dict[str, float | str]


def _first_number(value: Any) -> Optional[float]:
    match = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", str(value))
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def _as_bool(value: Any) -> Optional[bool]:
    text = str(value).strip().lower()
    if text in {"true", "yes", "y", "present", "positive", "1"}:
        return True
    if text in {"false", "no", "n", "absent", "negative", "0"}:
        return False
    return None


def _is_female(value: Any) -> Optional[bool]:
    """Parse a sex/gender value into a female flag. Kept separate from
    _as_bool (rather than teaching it "male"/"female" generally) because
    _as_bool's yes/no vocabulary is reused by unrelated flag lookups
    (e.g. "elderly") where "male"/"female" would be a nonsensical match."""
    text = str(value).strip().lower()
    if text in {"female", "f", "woman", "women"}:
        return True
    if text in {"male", "m", "man", "men"}:
        return False
    return None


class VariableBag:
    def __init__(self, variables: Iterable[dict[str, Any]]):
        self._items: list[tuple[str, Any, str]] = []
        for variable in variables:
            name = normalize_calculator_name(variable.get("name", ""))
            value = variable.get("value", "")
            unit = normalize_calculator_name(variable.get("unit", ""))
            self._items.append((name, value, unit))

    def number(self, *names: str) -> Optional[float]:
        normalized_names = [normalize_calculator_name(name) for name in names]
        for target in normalized_names:
            for name, value, _unit in self._items:
                if target and (target in name or name in target):
                    parsed = _first_number(value)
                    if parsed is not None:
                        return parsed
        return None

    def value_and_unit(self, *names: str) -> Optional[tuple[Any, str]]:
        normalized_names = [normalize_calculator_name(name) for name in names]
        for target in normalized_names:
            for name, value, unit in self._items:
                if target and (target in name or name in target):
                    return value, unit
        return None

    def value_and_unit_exact(self, *names: str) -> Optional[tuple[Any, str]]:
        """Return a value only when the normalized entity name matches exactly."""
        normalized_names = [normalize_calculator_name(name) for name in names]
        for target in normalized_names:
            for name, value, unit in self._items:
                if target and name == target:
                    return value, unit
        return None

    def number_exact(self, *names: str) -> Optional[float]:
        """Like number(), but requires an exact normalized-name match rather
        than bidirectional substring. Use when a shorter unrelated entity
        name (e.g. "creatinine") would otherwise substring-match a longer
        target ("urine creatinine") and silently bind the wrong value
        depending on the row's arbitrary entity order."""
        normalized_names = [normalize_calculator_name(name) for name in names]
        for target in normalized_names:
            for name, value, _unit in self._items:
                if target and name == target:
                    parsed = _first_number(value)
                    if parsed is not None:
                        return parsed
        return None

    def text(self, *names: str) -> str:
        normalized_names = [normalize_calculator_name(name) for name in names]
        for target in normalized_names:
            for name, value, _unit in self._items:
                if target and (target in name or name in target):
                    return str(value)
        return ""

    def flag(self, *names: str) -> Optional[bool]:
        text = self.text(*names)
        return _as_bool(text) if text else None


# The real dataset mixes units per case (height in m/cm, weight in kg/lbs,
# creatinine in mg/dL/µmol/L, calcium/glucose/BUN in mg/dL/mmol/L), but
# VariableBag.number() ignores units entirely, so every formula below was
# silently computing on whatever raw number it found regardless of scale
# (see #49 audit). Each map below converts a *normalize_calculator_name'd*
# unit string to the multiplier that produces the calculator's canonical
# unit; keys are what normalize_calculator_name actually produces --
# notably "µmol/L" normalizes to "mol l" (the micro sign is stripped as
# non-alphanumeric), not "umol l".
#
# #249: a unit missing from a map used to be read as canonical, so 3,120 g was taken as 3,120 kg and
# 6.0 mg/L creatinine as 6.0 mg/dL, with no error. The maps now carry the spellings seen in the gold
# entities of both splits and in the committed Extract-Solve extractions, and `_unit_factor` raises on
# a unit it does not know. A variable with no unit at all is still read as canonical.
_ALBUMIN_TO_G_DL = {"g dl": 1.0, "gm dl": 1.0, "g l": 0.1, "gm l": 0.1, "mg dl": 0.001}
_HEIGHT_TO_CM = {"cm": 1.0, "centimeter": 1.0, "centimeters": 1.0, "m": 100.0, "meter": 100.0, "meters": 100.0,
                 "metre": 100.0, "metres": 100.0, "in": 2.54, "inch": 2.54, "inches": 2.54, "ft": 30.48, "feet": 30.48}
_LB = 0.45359237
_WEIGHT_TO_KG = {"kg": 1.0, "kgs": 1.0, "kilogram": 1.0, "kilograms": 1.0, "lbs": _LB, "lb": _LB, "pound": _LB,
                 "pounds": _LB, "g": 0.001, "gm": 0.001, "gram": 0.001, "grams": 0.001, "oz": _LB / 16}
_CREATININE_TO_MG_DL = {"mg dl": 1.0, "mol l": 1 / 88.4, "umol l": 1 / 88.4, "micromol l": 1 / 88.4,
                        "mmol l": 1000 / 88.4, "mg l": 0.1}
_CALCIUM_TO_MG_DL = {"mg dl": 1.0, "mmol l": 4.0}
_BUN_TO_MG_DL = {"mg dl": 1.0, "mmol l": 2.8}
_GLUCOSE_TO_MG_DL = {"mg dl": 1.0, "mmol l": 18.0}


def _unit_factor(unit: str, conversions: dict[str, float], names: tuple[str, ...]) -> float:
    """Multiplier to the canonical unit. No unit: canonical, as before. A unit the map does not
    know raises, so the caller abstains instead of computing on the wrong scale (#249)."""
    if unit in conversions:
        return conversions[unit]
    if not unit:
        return 1.0
    raise ValueError(f"unrecognised unit '{unit}' for {names[0]}")


def _number_in_unit(vars: VariableBag, names: tuple[str, ...], conversions: dict[str, float]) -> Optional[float]:
    """Resolve `names` via VariableBag's fuzzy match (same rule as .number())
    and convert to the canonical unit `conversions` targets."""
    found = vars.value_and_unit(*names)
    if found is None:
        return None
    parsed = _first_number(found[0])
    if parsed is None:
        return None
    return parsed * _unit_factor(found[1], conversions, names)


def _number_exact_in_unit_or_fuzzy(
    vars: VariableBag, names: tuple[str, ...], conversions: dict[str, float]
) -> Optional[float]:
    """Prefer exact entity names before falling back to fuzzy unit matching."""
    normalized_names = [normalize_calculator_name(name) for name in names]
    for target in normalized_names:
        for name, value, unit in vars._items:
            if target and name == target:
                parsed = _first_number(value)
                if parsed is not None:
                    return parsed * _unit_factor(unit, conversions, names)
    return _number_in_unit(vars, names, conversions)


def _number_exact_or_fuzzy(vars: VariableBag, names: tuple[str, ...]) -> Optional[float]:
    """Prefer an exact entity name without treating zero as a missing value."""
    exact = vars.number_exact(*names)
    return exact if exact is not None else vars.number(*names)


def _albumin_g_per_dl(vars: VariableBag) -> Optional[float]:
    return _number_in_unit(vars, ("albumin",), _ALBUMIN_TO_G_DL)


def _format_number(value: float, *, digits: int = 4) -> str:
    decimal = Decimal(str(round(value, digits))).normalize()
    if decimal == decimal.to_integral():
        return str(decimal.quantize(Decimal("1")))
    return format(decimal, "f").rstrip("0").rstrip(".")


def _require(values: dict[str, Optional[float]]) -> dict[str, float]:
    missing = [name for name, value in values.items() if value is None]
    if missing:
        raise ValueError(f"missing variables: {', '.join(missing)}")
    return {name: float(value) for name, value in values.items() if value is not None}


def _bmi(vars: VariableBag) -> ToolComputation:
    values = _require({
        "weight_kg": _number_in_unit(vars, ("weight kg", "weight"), _WEIGHT_TO_KG),
        "height_cm": _number_in_unit(vars, ("height cm", "height"), _HEIGHT_TO_CM),
    })
    height_m = values["height_cm"] / 100
    answer = values["weight_kg"] / (height_m * height_m)
    return ToolComputation(_format_number(answer, digits=2), TOOL_STATUS_COMPUTED, "BMI computed from kg/cm.", values)


def _bsa(vars: VariableBag) -> ToolComputation:
    values = _require({
        "height_cm": _number_in_unit(vars, ("height cm", "height"), _HEIGHT_TO_CM),
        "weight_kg": _number_in_unit(vars, ("weight kg", "weight"), _WEIGHT_TO_KG),
    })
    answer = math.sqrt(values["height_cm"] * values["weight_kg"] / 3600)
    return ToolComputation(_format_number(answer, digits=3), TOOL_STATUS_COMPUTED, "Mosteller BSA.", values)


def _map(vars: VariableBag) -> ToolComputation:
    values = _require({
        "sbp": vars.number("systolic blood pressure", "systolic bp", "sbp"),
        "dbp": vars.number("diastolic blood pressure", "diastolic bp", "dbp"),
    })
    answer = (values["sbp"] + 2 * values["dbp"]) / 3
    return ToolComputation(_format_number(answer, digits=2), TOOL_STATUS_COMPUTED, "MAP from SBP/DBP.", values)


def _anion_gap(vars: VariableBag) -> ToolComputation:
    values = _require({
        "sodium": vars.number("sodium", "na"),
        "chloride": vars.number("chloride", "cl"),
        "bicarbonate": vars.number("bicarbonate", "hco3", "co2"),
    })
    answer = values["sodium"] - (values["chloride"] + values["bicarbonate"])
    return ToolComputation(_format_number(answer, digits=2), TOOL_STATUS_COMPUTED, "Anion gap.", values)


def _corrected_anion_gap(vars: VariableBag) -> ToolComputation:
    values = _require({
        "sodium": vars.number("sodium", "na"),
        "chloride": vars.number("chloride", "cl"),
        "bicarbonate": vars.number("bicarbonate", "hco3", "co2"),
        "albumin": _albumin_g_per_dl(vars),
    })
    ag = values["sodium"] - (values["chloride"] + values["bicarbonate"])
    answer = ag + 2.5 * (4 - values["albumin"])
    return ToolComputation(_format_number(answer, digits=2), TOOL_STATUS_COMPUTED, "Albumin-corrected anion gap.", values)


def _delta_gap(vars: VariableBag, *, corrected: bool = False) -> ToolComputation:
    # The real dataset never supplies a precomputed "anion gap"/"ag" entity
    # for these calculators -- only the raw labs it's built from -- so this
    # must compute it, not look it up (see #49 audit).
    values = _require({
        "sodium": vars.number("sodium", "na"),
        "chloride": vars.number("chloride", "cl"),
        "bicarbonate": vars.number("bicarbonate", "hco3", "co2"),
    })
    anion_gap = values["sodium"] - (values["chloride"] + values["bicarbonate"])
    label = "Delta gap."
    if corrected:
        albumin = _require({"albumin": _albumin_g_per_dl(vars)})["albumin"]
        anion_gap = anion_gap + 2.5 * (4 - albumin)
        values["albumin"] = albumin
        label = "Albumin-corrected delta gap."
    values["anion_gap"] = anion_gap
    answer = anion_gap - 12
    return ToolComputation(_format_number(answer, digits=2), TOOL_STATUS_COMPUTED, label, values)


def _delta_ratio(vars: VariableBag, *, corrected: bool = False) -> ToolComputation:
    values = _require({
        "sodium": vars.number("sodium", "na"),
        "chloride": vars.number("chloride", "cl"),
        "bicarbonate": vars.number("bicarbonate", "hco3", "co2"),
    })
    anion_gap = values["sodium"] - (values["chloride"] + values["bicarbonate"])
    label = "Delta ratio."
    if corrected:
        albumin = _require({"albumin": _albumin_g_per_dl(vars)})["albumin"]
        anion_gap = anion_gap + 2.5 * (4 - albumin)
        values["albumin"] = albumin
        label = "Albumin-corrected delta ratio."
    values["anion_gap"] = anion_gap
    answer = (anion_gap - 12) / (24 - values["bicarbonate"])
    return ToolComputation(_format_number(answer, digits=3), TOOL_STATUS_COMPUTED, label, values)


def _corrected_calcium(vars: VariableBag) -> ToolComputation:
    values = _require({
        "calcium": _number_in_unit(vars, ("calcium", "measured calcium"), _CALCIUM_TO_MG_DL),
        "albumin": _albumin_g_per_dl(vars),
    })
    answer = values["calcium"] + 0.8 * (4 - values["albumin"])
    return ToolComputation(_format_number(answer, digits=2), TOOL_STATUS_COMPUTED, "Corrected calcium.", values)


def _corrected_sodium(vars: VariableBag) -> ToolComputation:
    values = _require({
        "sodium": vars.number("sodium", "na"),
        "glucose": _number_in_unit(vars, ("glucose",), _GLUCOSE_TO_MG_DL),
    })
    # Hiller 1999 (the formula this dataset's ground truth is built on) uses
    # 0.024, not the Katz 1.6/100=0.016 constant this previously computed
    # with -- confirmed against ground_truth_explanation (#49 audit).
    answer = values["sodium"] + 0.024 * (values["glucose"] - 100)
    return ToolComputation(_format_number(answer, digits=2), TOOL_STATUS_COMPUTED, "Sodium correction (Hiller 1999, 0.024 factor).", values)


def _serum_osmolality(vars: VariableBag) -> ToolComputation:
    values = _require({
        "sodium": vars.number("sodium", "na"),
        "glucose": _number_in_unit(vars, ("glucose",), _GLUCOSE_TO_MG_DL),
        "bun": _number_in_unit(vars, ("bun", "blood urea nitrogen"), _BUN_TO_MG_DL),
    })
    answer = 2 * values["sodium"] + values["glucose"] / 18 + values["bun"] / 2.8
    return ToolComputation(_format_number(answer, digits=2), TOOL_STATUS_COMPUTED, "Calculated serum osmolality.", values)


def _fena(vars: VariableBag) -> ToolComputation:
    # Exact match tried first: "creatinine"/"sodium" are substrings of
    # "urine creatinine"/"urine sodium", so the fuzzy fallback can silently
    # bind the plasma/serum value to a "urine X" query depending on the
    # row's arbitrary entity order (see #49 audit).
    values = _require({
        "urine_sodium": _number_exact_or_fuzzy(vars, ("urine sodium", "urine na")),
        "plasma_creatinine": _number_exact_in_unit_or_fuzzy(vars, ("plasma creatinine", "serum creatinine"), _CREATININE_TO_MG_DL),
        "plasma_sodium": vars.number("plasma sodium", "serum sodium"),
        "urine_creatinine": _number_exact_in_unit_or_fuzzy(vars, ("urine creatinine",), _CREATININE_TO_MG_DL),
    })
    answer = (
        values["urine_sodium"]
        * values["plasma_creatinine"]
        / (values["plasma_sodium"] * values["urine_creatinine"])
        * 100
    )
    return ToolComputation(_format_number(answer, digits=3), TOOL_STATUS_COMPUTED, "Fractional excretion of sodium.", values)


_QTC_INTERVAL_UNITS = {
    "s",
    "sec",
    "second",
    "seconds",
    "ms",
    "msec",
    "millisecond",
    "milliseconds",
}
_QTC_RATE_UNITS = {"bpm", "beats per minute", "beats/min"}


def _qtc_rr_and_heart_rate(
    vars: VariableBag,
) -> tuple[Optional[float], Optional[float]]:
    """Resolve RR interval / heart rate without the respiratory-rate collision.

    A bidirectional substring match on ``rr`` binds an entity literally named
    ``RR`` (respiratory rate). Unless that entity's unit is exactly ``bpm`` or
    ``ms``, the raw number was previously used as ``rr_seconds``. Only exact
    names are accepted for the ``rr``-specific lookups below; a bare ``rr``
    is an interval only when its unit is an interval unit, and a rate unit
    only when no explicit heart rate exists.

    Heart rate itself stays exact-first-then-fuzzy (``_number_exact_or_fuzzy``),
    not exact-only: real entities are phrased as e.g. "Heart Rate or Pulse",
    which an exact-only match on "heart rate"/"hr" never matches, silently
    failing every QTc case that has no separately-named RR entity at all
    (verified: broke all 4 QTc calculators, 80/440 cases, in an earlier
    version of this fix).
    """
    heart_rate = _number_exact_or_fuzzy(vars, ("heart rate", "hr"))
    rr_input = vars.value_and_unit_exact(
        "rr interval",
        "rr interval or heart rate",
    )
    if rr_input is None:
        rr_input = vars.value_and_unit_exact("rr")
        if rr_input is not None and rr_input[1] not in (
            _QTC_INTERVAL_UNITS | _QTC_RATE_UNITS
        ):
            rr_input = None
    rr_seconds = None
    if rr_input is not None:
        parsed = _first_number(rr_input[0])
        unit = rr_input[1]
        if parsed is not None:
            if unit in _QTC_RATE_UNITS:
                if heart_rate is None:
                    heart_rate = parsed
            elif unit in {"ms", "msec", "millisecond", "milliseconds"}:
                rr_seconds = parsed / 1000
            else:
                rr_seconds = parsed
    return rr_seconds, heart_rate


def _qtc(kind: str) -> Callable[[VariableBag], ToolComputation]:
    def compute(vars: VariableBag) -> ToolComputation:
        qt_ms = vars.number("qt", "qt interval")
        rr_seconds, heart_rate = _qtc_rr_and_heart_rate(vars)
        if qt_ms is None or (rr_seconds is None and heart_rate is None):
            raise ValueError("missing variables: qt_ms and rr_seconds_or_heart_rate")
        values = {
            "qt_ms": qt_ms,
            "rr_seconds": rr_seconds if rr_seconds is not None else 60 / float(heart_rate),
            "heart_rate": heart_rate if heart_rate is not None else 60 / float(rr_seconds),
        }
        rr = values["rr_seconds"]
        qt = values["qt_ms"]
        if kind == "bazett":
            answer = qt / math.sqrt(rr)
        elif kind == "fridericia":
            answer = qt / (rr ** (1 / 3))
        elif kind == "framingham":
            answer = qt + 154 * (1 - rr)
        elif kind == "hodges":
            answer = qt + 1.75 * (values["heart_rate"] - 60)
        else:
            raise ValueError(f"unsupported QTc formula: {kind}")
        return ToolComputation(_format_number(answer, digits=1), TOOL_STATUS_COMPUTED, f"QTc {kind}.", values)
    return compute


def _crcl(vars: VariableBag) -> ToolComputation:
    # Cockcroft-Gault uses an "adjusted weight", not raw weight (see #49
    # audit -- ground_truth_explanation walks BMI -> IBW -> ABW for every
    # real case, and the plain-weight version is wrong for 12/20 of them):
    # BMI<18.5 (underweight): actual weight. 18.5<=BMI<25 (normal): the
    # smaller of IBW/actual. BMI>=25 (overweight/obese): adjusted body
    # weight ABW = IBW + 0.4*(actual - IBW).
    values = _require({
        "age": vars.number("age"),
        "weight_kg": _number_in_unit(vars, ("weight kg", "weight"), _WEIGHT_TO_KG),
        "height_cm": _number_in_unit(vars, ("height cm", "height"), _HEIGHT_TO_CM),
        "serum_creatinine": _number_in_unit(vars, ("serum creatinine", "creatinine"), _CREATININE_TO_MG_DL),
    })
    female = _is_female(vars.text("sex", "female", "sex female", "gender")) is True
    height_m = values["height_cm"] / 100
    bmi = values["weight_kg"] / (height_m * height_m)
    height_in = values["height_cm"] * 0.393701
    ibw = (45.5 if female else 50.0) + 2.3 * (height_in - 60)
    if bmi < 18.5:
        adjusted_weight = values["weight_kg"]
    elif bmi < 25:
        adjusted_weight = min(ibw, values["weight_kg"])
    else:
        adjusted_weight = ibw + 0.4 * (values["weight_kg"] - ibw)
    gender_coefficient = 0.85 if female else 1.0
    answer = ((140 - values["age"]) * adjusted_weight * gender_coefficient) / (values["serum_creatinine"] * 72)
    values["bmi"] = bmi
    values["ideal_body_weight_kg"] = ibw
    values["adjusted_weight_kg"] = adjusted_weight
    values["gender_coefficient"] = gender_coefficient
    return ToolComputation(_format_number(answer, digits=2), TOOL_STATUS_COMPUTED, "Cockcroft-Gault with BMI-adjusted weight.", values)


def _free_water_deficit(vars: VariableBag) -> ToolComputation:
    values = _require({
        "weight_kg": _number_in_unit(vars, ("weight kg", "weight"), _WEIGHT_TO_KG),
        "sodium": vars.number("sodium", "serum sodium", "na"),
        "age": vars.number("age"),
    })
    female = _is_female(vars.text("sex", "female", "sex female", "gender")) is True
    age = values["age"]
    # Age bracket, not a literal "elderly" entity (the real dataset never
    # supplies one -- see #49 audit): child <18 always 0.6; adult 18-64
    # male 0.6/female 0.5; elderly >64 male 0.5/female 0.45.
    if age < 18:
        tbw_factor = 0.6
    elif age <= 64:
        tbw_factor = 0.6 if not female else 0.5
    else:
        tbw_factor = 0.5 if not female else 0.45
    answer = tbw_factor * values["weight_kg"] * (values["sodium"] / 140 - 1)
    values["tbw_factor"] = tbw_factor
    return ToolComputation(_format_number(answer, digits=2), TOOL_STATUS_COMPUTED, "Free water deficit.", values)


def _parse_date(text: str) -> Optional[datetime]:
    # Entity values sometimes carry a display hint, e.g. "01/12/2006 (MM/DD/YYYY)".
    # Parse the date token while keeping the accepted formats explicit.
    match = re.search(r"\b(?:\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})\b", text.strip())
    if not match:
        return None
    text = match.group(0)
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _lmp(vars: VariableBag) -> Optional[datetime]:
    # "last menstrual date" is queried first (matching the real dataset's
    # exact key) so this never falls back to a bare "date" alias, which
    # would ambiguously also match a "Current Date" entity when both are
    # present in the same row (see #49 audit -- Estimated Gestational Age).
    return _parse_date(vars.text("last menstrual date", "last menstrual period", "lmp"))


def _estimated_date_of_conception(vars: VariableBag) -> ToolComputation:
    lmp = _lmp(vars)
    if lmp is None:
        raise ValueError("missing variables: last_menstrual_period")
    answer = lmp + timedelta(days=14)
    return ToolComputation(
        answer.strftime("%m/%d/%Y"), TOOL_STATUS_COMPUTED, "Estimated date of conception: LMP + 14 days.",
        {"last_menstrual_period": lmp.strftime("%m/%d/%Y")},
    )


def _estimated_due_date(vars: VariableBag) -> ToolComputation:
    lmp = _lmp(vars)
    cycle_length = vars.number("cycle length")
    if lmp is None or cycle_length is None:
        raise ValueError("missing variables: last_menstrual_period, cycle_length")
    answer = lmp + timedelta(days=280 + (cycle_length - 28))
    return ToolComputation(
        answer.strftime("%m/%d/%Y"), TOOL_STATUS_COMPUTED, "Estimated due date: Naegele's rule adjusted for cycle length.",
        {"last_menstrual_period": lmp.strftime("%m/%d/%Y"), "cycle_length": cycle_length},
    )


def _estimated_gestational_age(vars: VariableBag) -> ToolComputation:
    lmp = _lmp(vars)
    current = _parse_date(vars.text("current date", "today's date", "today"))
    if lmp is None or current is None:
        raise ValueError("missing variables: last_menstrual_period, current_date")
    delta_days = (current - lmp).days
    weeks, days = divmod(delta_days, 7)
    answer = f"({weeks} weeks, {days} days)"
    return ToolComputation(
        answer, TOOL_STATUS_COMPUTED, "Estimated gestational age: current date minus LMP.",
        {"last_menstrual_period": lmp.strftime("%m/%d/%Y"), "current_date": current.strftime("%m/%d/%Y"), "days_elapsed": delta_days},
    )


TOOL_CALCULATORS: dict[str, Callable[[VariableBag], ToolComputation]] = {
    "Body Mass Index (BMI)": _bmi,
    "Body Surface Area": _bsa,
    "Mean Arterial Pressure (MAP)": _map,
    "Anion Gap": _anion_gap,
    "Corrected Calcium": _corrected_calcium,
    "Sodium Correction for Hyperglycemia": _corrected_sodium,
    "Osmolal Gap": _serum_osmolality,
    "Serum Osmolality": _serum_osmolality,
    "Fractional Excretion of Sodium (FENa)": _fena,
    "QTc Bazett Calculator": _qtc("bazett"),
    "QTc Fridericia Calculator": _qtc("fridericia"),
    "QTc Framingham Calculator": _qtc("framingham"),
    "QTc Hodges Calculator": _qtc("hodges"),
    "Creatinine Clearance (Cockcroft-Gault)": _crcl,
    "Free Water Deficit": _free_water_deficit,
}


SPECIAL_CALCULATOR_NAMES = {
    "albumin corrected anion gap": _corrected_anion_gap,
    "albumin corrected delta gap": lambda vars: _delta_gap(vars, corrected=True),
    "albumin corrected delta ratio": lambda vars: _delta_ratio(vars, corrected=True),
    "delta gap": _delta_gap,
    "delta ratio": _delta_ratio,
    "estimated date of conception": _estimated_date_of_conception,
    "estimated due date": _estimated_due_date,
    "estimated gestational age": _estimated_gestational_age,
}

REQUIRED_VARIABLE_NAMES: dict[str, tuple[str, ...]] = {
    "Body Mass Index (BMI)": ("weight", "height"),
    "Body Surface Area": ("height", "weight"),
    "Mean Arterial Pressure (MAP)": (
        "systolic blood pressure",
        "diastolic blood pressure",
    ),
    "Anion Gap": ("sodium", "chloride", "bicarbonate"),
    "Corrected Calcium": ("calcium", "albumin"),
    "Sodium Correction for Hyperglycemia": ("sodium", "glucose"),
    "Osmolal Gap": ("sodium", "glucose", "blood urea nitrogen"),
    "Serum Osmolality": ("sodium", "glucose", "blood urea nitrogen"),
    "Fractional Excretion of Sodium (FENa)": (
        "urine sodium",
        "serum creatinine",
        "serum sodium",
        "urine creatinine",
    ),
    "QTc Bazett Calculator": (
        "QT interval",
        "RR interval or heart rate",
    ),
    "QTc Fridericia Calculator": (
        "QT interval",
        "RR interval or heart rate",
    ),
    "QTc Framingham Calculator": (
        "QT interval",
        "RR interval or heart rate",
    ),
    "QTc Hodges Calculator": (
        "QT interval",
        "RR interval or heart rate",
    ),
    "Creatinine Clearance (Cockcroft-Gault)": (
        "age",
        "weight",
        "height",
        "serum creatinine",
        "sex",
    ),
    "Free Water Deficit": ("age", "weight", "sodium", "sex"),
}

SPECIAL_REQUIRED_VARIABLE_NAMES: dict[str, tuple[str, ...]] = {
    "albumin corrected anion gap": (
        "sodium",
        "chloride",
        "bicarbonate",
        "albumin",
    ),
    "albumin corrected delta gap": (
        "sodium",
        "chloride",
        "bicarbonate",
        "albumin",
    ),
    "albumin corrected delta ratio": (
        "sodium",
        "chloride",
        "bicarbonate",
        "albumin",
    ),
    "delta gap": ("sodium", "chloride", "bicarbonate"),
    "delta ratio": ("sodium", "chloride", "bicarbonate"),
    "estimated date of conception": ("last menstrual date",),
    "estimated due date": ("last menstrual date", "cycle length"),
    "estimated gestational age": ("current date", "last menstrual date"),
}


def has_tool_calculator(calculator_name: str) -> bool:
    canonical = canonical_formula_name(calculator_name)
    normalized = normalize_calculator_name(calculator_name)
    return canonical in TOOL_CALCULATORS or normalized in SPECIAL_CALCULATOR_NAMES


def required_variable_names(calculator_name: str) -> tuple[str, ...]:
    """Return solver-facing variable names for extraction prompts."""

    normalized = normalize_calculator_name(calculator_name)
    if normalized in SPECIAL_REQUIRED_VARIABLE_NAMES:
        return SPECIAL_REQUIRED_VARIABLE_NAMES[normalized]
    canonical = canonical_formula_name(calculator_name)
    return REQUIRED_VARIABLE_NAMES.get(canonical, ())


def compute_tool_answer(calculator_name: str, analysis: dict[str, Any]) -> ToolComputation:
    variables = analysis.get("variables", [])
    if not isinstance(variables, list):
        raise ValueError("analysis variables must be a list")
    bag = VariableBag(variables)
    normalized = normalize_calculator_name(calculator_name)
    if normalized in SPECIAL_CALCULATOR_NAMES:
        return SPECIAL_CALCULATOR_NAMES[normalized](bag)
    canonical = canonical_formula_name(calculator_name)
    calculator = TOOL_CALCULATORS.get(canonical)
    if calculator is None:
        raise ValueError(f"no deterministic calculator for {calculator_name}")
    return calculator(bag)


def variables_from_relevant_entities(raw: str) -> list[dict[str, Any]]:
    """Convert a MedCalc-Bench `relevant_entities` cell (a Python dict-literal
    string, e.g. "{'sex': 'Male', 'age': [59, 'years']}") into the
    {"name", "value", "unit"} list VariableBag expects. Values are either a
    bare scalar (bool/str) or a [value, unit] pair."""
    entities = ast.literal_eval(raw)
    variables: list[dict[str, Any]] = []
    for name, value in entities.items():
        if isinstance(value, bool):
            variables.append({"name": name, "value": "true" if value else "false", "unit": ""})
        elif isinstance(value, list):
            entity_value, unit = value[0], value[1] if len(value) > 1 else ""
            variables.append({"name": name, "value": str(entity_value), "unit": str(unit)})
        else:
            variables.append({"name": name, "value": str(value), "unit": ""})
    return variables
