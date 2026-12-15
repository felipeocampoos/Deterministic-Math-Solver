"""MIMIC-IV calculator cases, v2: thirteen more MedCalc-Bench calculators on the v1 design (issue #222).

Same construction as adapters/mimic_calc_adapter.py (v1), which this module imports and leaves
unchanged: one case is one hospital admission (hadm_id) of an adult first ICU stay in MIMIC-IV v3.1,
the note is its MIMIC-IV-Note v2.2 discharge summary (trimmed before the hospital course past
--max-note-words), the variables are first values from the mimic-code concept tables
(`mimiciv_derived`, DuckDB build), the gold answer is the MedCalc-Bench rule applied to those
variables, and a case is kept only when every numeric variable value appears verbatim in the note.

Calculators (MedCalc-Bench test-set names, so calculator_formulas lookup and the prompts are unchanged;
question text verbatim from the MedCalc-Bench-Verified test split):

    CKD-EPI Equations for Glomerular Filtration Rate (2021, race-free)   sex, age, creatinine
    Sodium Correction for Hyperglycemia                                  sodium, glucose
    Delta Gap / Delta Ratio                                              sodium, chloride, bicarbonate
    Albumin Corrected Delta Gap / Albumin Corrected Delta Ratio          + albumin
    Fibrosis-4 (FIB-4) Index for Liver Fibrosis                          age, AST, ALT, platelet count
    Free Water Deficit                                                   sex, age, weight, sodium
    Body Surface Area Calculator                                         height, weight
    Ideal Body Weight                                                    sex, height
    Adjusted Body Weight                                                 sex, height, weight
    Creatinine Clearance (Cockcroft-Gault Equation)                      sex, age, height, weight, creatinine
    LDL Calculated                                                       total cholesterol, HDL, triglycerides

Sources: age and sex from icustay_detail (admission_age, gender); sodium, chloride, bicarbonate,
albumin, glucose and creatinine from the first `chemistry` row of the admission with every needed value
(as v1); AST and ALT from the first `enzyme` row with both; platelet count from the first
`complete_blood_count` row; height and weight from first_day_height / first_day_weight (weight_admit),
as v1's BMI. No mimiciv_derived table holds lipids, so LDL reads `mimiciv_hosp.labevents`: the first
blood specimen of the admission that has total cholesterol, HDL, triglycerides and the laboratory's own
calculated LDL, with the itemids resolved by label from `mimiciv_hosp.d_labitems` ('Cholesterol, Total',
'Cholesterol, HDL', 'Triglycerides', 'Cholesterol, LDL, Calculated'; expected 50907, 50904, 51000,
50905) and written to extract_report.json so they can be checked. The laboratory's calculated LDL is the
independent check for this calculator (kept only when the Friedewald gold is within 1 mg/dL of it, the
reported value being an integer); the twelve other calculators have no concept score, like v1's
equations. LDL comes from the whole admission, not the first ICU day, because lipid panels are rarely
drawn in the ICU. If the DuckDB has no mimiciv_hosp schema, extract records the error for LDL and
continues.

Gold rules. Each rule is implemented here (`gold_from_entities`, unrounded, any MedCalc-Bench test-set
unit) following ncbi-nlp/MedCalc-Bench calculator_implementations (ckd-epi_2021_creatinine.py with the
published kappa/alpha, sodium_correction_hyperglycemia.py, delta_gap.py, delta_ratio.py,
albumin_corrected_delta_gap.py, albumin_delta_ratio.py, fibrosis_4.py, free_water_deficit.py,
bsa_calculator.py, ideal_body_weight.py, adjusted_body_weight.py, creatinine_clearance.py,
ldl_calculated.py). The repo's hand-written library (tool_calculators.py, the Extract-Solve arm) covers
eight of them (Body Surface Area, Sodium Correction, Delta Gap, Delta Ratio, the two albumin-corrected
variants, Creatinine Clearance, Free Water Deficit); its answers are rounded for display (2 or 3
decimals), too coarse for a gold value when the answer is small (a free water deficit of 0.13 kg), so it
is used as a second implementation: extract keeps a candidate only when the library agrees within
LIBRARY_TOLERANCE. tests/test_mimic_calc_v2_adapter.py applies `gold_from_entities` (and, for the eight,
the library) to every MedCalc-Bench-Verified test row of the thirteen calculators and requires the
Ground Truth Answer's Lower/Upper Limit band: 260/260 rows at the pinned revision (20 per calculator).
Two kinds of candidate are excluded at extract because the rule is undefined or the two implementations
disagree there: Delta Ratio and its albumin-corrected form when bicarbonate is 24 mEq/L (division by
zero), and Creatinine Clearance when 24.9 < BMI < 25, where MedCalc-Bench treats the patient as
overweight (BMI <= 24.9 is normal) and the library as normal (BMI < 25).

What the note-support filter checks. It checks numeric values only (v1 `numeric_values`): every number
above, age included, must appear in the note as written. Sex is a string input of five calculators
(CKD-EPI, Free Water Deficit, Ideal and Adjusted Body Weight, Creatinine Clearance) and comes from the
structured `gender` field; the filter does not verify it. report.json records, for the kept cases with
a sex input, how often the note's own "Sex: M/F" header agrees with the structured value, disagrees, or
is absent, as an audit only (no case is dropped on it).

Ids and overlap. Note IDs are `mimicv2-<hadm_id>-<index>` (v1: `mimic-...`), so v1 and v2 cases never
collide. Within v2 an admission is used at most once (as v1); an admission may appear in both v1 and v2
for different calculators, and report.json counts those (`overlap_with_v1`, from the v1 test.jsonl
given by --v1-cases).

Outputs in datasets/mimic_calc_v2/: candidates.jsonl, test.jsonl and formulas.json stay on the cluster
(gitignored, as v1); report.json, extract_report.json and provenance.json hold counts only and are
committed. formulas.json is `{}` because all thirteen calculators are in
calculator_formulas.CALCULATOR_FORMULAS.

RUNBOOK (cluster; from gpt_and_med_lm_evaluation/ of a checkout of this branch, with the DuckDB venv
that ran v1, e.g. bodhi-runs/env-mimic; DB and notes default to the v1 paths)

    cd <repo>/gpt_and_med_lm_evaluation
    <env-mimic>/bin/python -m pytest -q tests/test_mimic_calc_adapter.py tests/test_mimic_calc_v2_adapter.py   # needs pytest in the venv
    <env-mimic>/bin/python adapters/mimic_calc_v2_adapter.py extract \\
        --db /path/to/mimic4.db --out datasets/mimic_calc_v2
    <env-mimic>/bin/python adapters/mimic_calc_v2_adapter.py build \\
        --notes /path/to/mimic-iv-note/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz \\
        --out datasets/mimic_calc_v2 --v1-cases datasets/mimic_calc/test.jsonl
    git add datasets/mimic_calc_v2/report.json datasets/mimic_calc_v2/extract_report.json \\
        datasets/mimic_calc_v2/provenance.json      # counts only; never test.jsonl / candidates.jsonl

Then run the evaluation on datasets/mimic_calc_v2/test.jsonl exactly as on v1's test.jsonl
(EXTRA_CALCULATOR_FORMULAS_PATH=datasets/mimic_calc_v2/formulas.json).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adapters import mimic_calc_adapter as v1  # noqa: E402
from calculator_formulas import formula_present  # noqa: E402
import tool_calculators as lib  # noqa: E402

DEFAULT_OUT = "datasets/mimic_calc_v2"
DEFAULT_V1_CASES = "datasets/mimic_calc/test.jsonl"
DEFAULT_SEED = 20261028
ID_PREFIX = "mimicv2"
TOLERANCE = v1.TOLERANCE
NOTE_TYPE = v1.NOTE_TYPE
LIBRARY_TOLERANCE = 0.0051  # tool_calculators rounds its answer to 2 (or 3) decimals
LDL_CONCEPT_TOLERANCE = 1.0  # mg/dL; the laboratory reports calculated LDL as an integer
LIPID_LABELS = {"tc": "Cholesterol, Total", "hdl": "Cholesterol, HDL", "tg": "Triglycerides",
                "ldl_calc": "Cholesterol, LDL, Calculated"}

# MedCalc-Bench-Verified test-split question text per calculator (verbatim; one question per calculator).
QUESTIONS = {
    'CKD-EPI Equations for Glomerular Filtration Rate': "Using the 2021 CKD-EPI Creatinine equation, what is the patient's Glomerular Filtration Rate (GFR) in terms of mL/min/1.73 m²?" + v1.ADMIT,
    'Sodium Correction for Hyperglycemia': "What is the patient's corrected sodium concentration for hyperglycemia in terms of mEq/L? Use the sodium correction equation based on the one derived in Hillier, 1999." + v1.ADMIT,
    'Delta Gap': "What is the patient's delta gap in mEq/L?" + v1.ADMIT,
    'Delta Ratio': "What is the patient's delta ratio?" + v1.ADMIT,
    'Albumin Corrected Delta Gap': "What is the patient's albumin corrected delta gap in mEq/L?" + v1.ADMIT,
    'Albumin Corrected Delta Ratio': "What is the patient's albumin corrected delta ratio?" + v1.ADMIT,
    'Fibrosis-4 (FIB-4) Index for Liver Fibrosis': "What is the patient's score of the Fibrosis 4 Index?" + v1.ADMIT,
    'Free Water Deficit': "What is the patient's free water deficit in terms of kg? The desired serum sodium concentration is 140 mEq/L." + v1.ADMIT,
    'Body Surface Area Calculator': "What is the patient's body surface area? Please output your answer in terms of m²." + v1.ADMIT,
    'Ideal Body Weight': "Using the Devine formula, what is the patient's ideal body weight?" + v1.ADMIT,
    'Adjusted Body Weight': "Using the adjusted body weight formula, what is the patient's adjusted body weight in terms of kg?" + v1.ADMIT,
    'Creatinine Clearance (Cockcroft-Gault Equation)': "What is the patient's Creatinine Clearance using the Cockroft-Gault Equation in terms of mL/min? You should use the patient's adjusted body weight in kg instead of the patient's actual body weight if the patient is overweight or obese based on their BMI. If the patient's BMI's normal, set their adjusted body weight to the minimum of the ideal body and actual weight. If the patient is underweight, please set their adjusted body weight to their actual body weight." + v1.ADMIT,
    'LDL Calculated': "What is the patient's LDL cholestrol concentration? Please outuput your answer in terms of mg/dL." + v1.ADMIT,
}
CATEGORY = {
    'CKD-EPI Equations for Glomerular Filtration Rate': 'lab test',
    'Sodium Correction for Hyperglycemia': 'lab test',
    'Delta Gap': 'lab test',
    'Delta Ratio': 'lab test',
    'Albumin Corrected Delta Gap': 'lab test',
    'Albumin Corrected Delta Ratio': 'lab test',
    'Fibrosis-4 (FIB-4) Index for Liver Fibrosis': 'lab test',
    'Free Water Deficit': 'lab test',
    'Body Surface Area Calculator': 'physical',
    'Ideal Body Weight': 'physical',
    'Adjusted Body Weight': 'physical',
    'Creatinine Clearance (Cockcroft-Gault Equation)': 'lab test',
    'LDL Calculated': 'lab test',
}
SEX_INPUT = {"CKD-EPI Equations for Glomerular Filtration Rate", "Free Water Deficit", "Ideal Body Weight",
             "Adjusted Body Weight", "Creatinine Clearance (Cockcroft-Gault Equation)"}

# ----------------------------------------------------------------------------------------------
# SQL: one query per calculator on v1's adult first-ICU-stay base.
# ----------------------------------------------------------------------------------------------

def first_row(table: str, cols: List[str]) -> str:
    """First row of the admission (by charttime, then specimen_id) in a mimiciv_derived table with every column non-null."""
    notnull = " and ".join(f"{c} is not null" for c in cols)
    return (f"(select hadm_id, {', '.join(cols)}, row_number() over (partition by hadm_id order by charttime, specimen_id) rn "
            f"from mimiciv_derived.{table} where {notnull})")


def chem(cols: List[str], alias: str = "c") -> str:
    return f"join {first_row('chemistry', cols)} {alias} on {alias}.hadm_id = b.hadm_id and {alias}.rn = 1"


HW = """join mimiciv_derived.first_day_height h on h.stay_id = b.stay_id
join mimiciv_derived.first_day_weight w on w.stay_id = b.stay_id
where h.height between 120 and 230 and w.weight_admit between 30 and 300"""
AG = ["sodium", "chloride", "bicarbonate"]

SQL = {
    "CKD-EPI Equations for Glomerular Filtration Rate": v1.BASE + f"""
select b.*, c.creatinine from base b {chem(['creatinine'])}
where c.creatinine > 0""",
    "Sodium Correction for Hyperglycemia": v1.BASE + f"""
select b.*, c.sodium, c.glucose from base b {chem(['sodium', 'glucose'])}""",
    "Delta Gap": v1.BASE + f"""
select b.*, c.sodium, c.chloride, c.bicarbonate from base b {chem(AG)}""",
    "Delta Ratio": v1.BASE + f"""
select b.*, c.sodium, c.chloride, c.bicarbonate from base b {chem(AG)}""",
    "Albumin Corrected Delta Gap": v1.BASE + f"""
select b.*, c.sodium, c.chloride, c.bicarbonate, c.albumin from base b {chem(AG + ['albumin'])}""",
    "Albumin Corrected Delta Ratio": v1.BASE + f"""
select b.*, c.sodium, c.chloride, c.bicarbonate, c.albumin from base b {chem(AG + ['albumin'])}""",
    "Fibrosis-4 (FIB-4) Index for Liver Fibrosis": v1.BASE + f"""
select b.*, e.ast, e.alt, p.platelet from base b
join {first_row('enzyme', ['ast', 'alt'])} e on e.hadm_id = b.hadm_id and e.rn = 1
join {first_row('complete_blood_count', ['platelet'])} p on p.hadm_id = b.hadm_id and p.rn = 1
where e.ast > 0 and e.alt > 0 and p.platelet > 0""",
    "Free Water Deficit": v1.BASE + f"""
select b.*, w.weight_admit as weight, c.sodium from base b
join mimiciv_derived.first_day_weight w on w.stay_id = b.stay_id {chem(['sodium'])}
where w.weight_admit between 30 and 300""",
    "Body Surface Area Calculator": v1.BASE + f"""
select b.*, h.height, w.weight_admit as weight from base b
{HW}""",
    "Ideal Body Weight": v1.BASE + """
select b.*, h.height from base b join mimiciv_derived.first_day_height h on h.stay_id = b.stay_id
where h.height between 120 and 230""",
    "Adjusted Body Weight": v1.BASE + f"""
select b.*, h.height, w.weight_admit as weight from base b
{HW}""",
    "Creatinine Clearance (Cockcroft-Gault Equation)": v1.BASE + f"""
select b.*, h.height, w.weight_admit as weight, c.creatinine from base b {chem(['creatinine'])}
{HW} and c.creatinine > 0""",
    "LDL Calculated": v1.BASE + """
, items as (
  select itemid, label from mimiciv_hosp.d_labitems
  where fluid = 'Blood' and label in ('Cholesterol, Total', 'Cholesterol, HDL', 'Triglycerides', 'Cholesterol, LDL, Calculated'))
, lip as (
  select le.hadm_id, le.specimen_id, min(le.charttime) as charttime,
         max(case when i.label = 'Cholesterol, Total' then le.valuenum end) as tc,
         max(case when i.label = 'Cholesterol, HDL' then le.valuenum end) as hdl,
         max(case when i.label = 'Triglycerides' then le.valuenum end) as tg,
         max(case when i.label = 'Cholesterol, LDL, Calculated' then le.valuenum end) as ldl_calc
  from mimiciv_hosp.labevents le join items i on i.itemid = le.itemid
  where le.hadm_id is not null and le.valuenum is not null
  group by le.hadm_id, le.specimen_id)
select b.*, l.tc, l.hdl, l.tg, l.ldl_calc as concept from base b join (
  select *, row_number() over (partition by hadm_id order by charttime, specimen_id) rn
  from lip where tc is not null and hdl is not null and tg is not null and ldl_calc is not null) l
  on l.hadm_id = b.hadm_id and l.rn = 1""",
}
LIPID_ITEMS_SQL = ("select itemid, label, fluid from mimiciv_hosp.d_labitems where fluid = 'Blood' and label in "
                   "('Cholesterol, Total', 'Cholesterol, HDL', 'Triglycerides', 'Cholesterol, LDL, Calculated') order by itemid")

# ----------------------------------------------------------------------------------------------
# Rules. Entities use the MedCalc-Bench test-set names and units; gold_from_entities accepts any
# test-set unit, so the same function is validated on MedCalc-Bench rows and applied to MIMIC rows.
# ----------------------------------------------------------------------------------------------

def _female(entities: Dict[str, Any]) -> bool:
    return entities["sex"] == "Female"


def height_cm(v: List[Any]) -> float:
    x, unit = float(v[0]), v[1]
    return {"cm": x, "m": x * 100.0, "in": x * 2.54, "ft": x * 30.48}[unit]


def weight_kg(v: List[Any]) -> float:
    x, unit = float(v[0]), v[1]
    return {"kg": x, "lbs": x * 0.453592, "g": x / 1000.0}[unit]


def creatinine_mg_dl(v: List[Any]) -> float:
    x, unit = float(v[0]), v[1]
    return x / 88.4 if unit in ("µmol/L", "umol/L") else x  # 113.12 g/mol, as MedCalc-Bench converts


def lipid_mg_dl(v: List[Any], molar_mass: float) -> float:
    x, unit = float(v[0]), v[1]
    return x * molar_mass / 10.0 if unit == "mmol/L" else x


def ckd_epi_2021(creatinine: float, age: float, female: bool) -> float:
    kappa, alpha = (0.7, -0.241) if female else (0.9, -0.302)
    r = creatinine / kappa
    return 142.0 * min(r, 1.0) ** alpha * max(r, 1.0) ** -1.200 * 0.9938 ** age * (1.012 if female else 1.0)


def ideal_body_weight(height: float, female: bool) -> float:
    """Devine: 50 kg (male) or 45.5 kg (female) + 2.3 kg per inch over 60 in; height in cm."""
    return (45.5 if female else 50.0) + 2.3 * (height / 2.54 - 60.0)


def adjusted_body_weight(weight: float, height: float, female: bool) -> float:
    ibw = ideal_body_weight(height, female)
    return ibw + 0.4 * (weight - ibw)


def fib4(age: float, ast: float, alt: float, platelets_per_ul: float) -> float:
    return age * ast / ((platelets_per_ul / 1000.0) * math.sqrt(alt))


def ldl_friedewald(tc: float, hdl: float, tg: float) -> float:
    return tc - hdl - tg / 5.0


def mEq(v: List[Any]) -> float:
    """Sodium, chloride and bicarbonate: mmol/L and mEq/L are the same number for monovalent ions."""
    return float(v[0])


def albumin_g_dl(v: List[Any]) -> float:
    x, unit = float(v[0]), v[1]
    return {"g/dL": x, "g/L": x / 10.0, "mg/dL": x / 1000.0}[unit]


def glucose_mg_dl(v: List[Any]) -> float:
    x, unit = float(v[0]), v[1]
    return x * 18.016 if unit == "mmol/L" else x  # 180.16 g/mol


def anion_gap(e: Dict[str, Any], albumin_corrected: bool) -> float:
    ag = mEq(e["Sodium"]) - (mEq(e["Chloride"]) + mEq(e["Bicarbonate"]))
    return ag + 2.5 * (4.0 - albumin_g_dl(e["Albumin"])) if albumin_corrected else ag


def free_water_deficit(age: float, female: bool, weight: float, sodium: float) -> float:
    tbw = 0.6 if age < 18 else (0.5 if female else 0.6) if age < 65 else (0.45 if female else 0.5)
    return tbw * weight * (sodium / 140.0 - 1.0)


def cockcroft_gault(age: float, female: bool, weight: float, height: float, creatinine: float) -> float:
    """MedCalc-Bench weight rule: BMI < 18.5 actual weight; 18.5-24.9 min(IBW, actual); above, adjusted body weight."""
    bmi = weight / (height / 100.0) ** 2
    if bmi < 18.5:
        w = weight
    elif bmi <= 24.9:
        w = min(ideal_body_weight(height, female), weight)
    else:
        w = adjusted_body_weight(weight, height, female)
    return (140.0 - age) * w * (0.85 if female else 1.0) / (72.0 * creatinine)


def gold_from_entities(calc: str, e: Dict[str, Any]) -> float:
    """The MedCalc-Bench answer for one Relevant Entities dict (any test-set unit), unrounded."""
    if calc == "CKD-EPI Equations for Glomerular Filtration Rate":
        return ckd_epi_2021(creatinine_mg_dl(e["creatinine"]), float(e["age"][0]), _female(e))
    if calc == "Sodium Correction for Hyperglycemia":
        return mEq(e["Sodium"]) + 0.024 * (glucose_mg_dl(e["Glucose"]) - 100.0)
    if calc in ("Delta Gap", "Albumin Corrected Delta Gap"):
        return anion_gap(e, calc.startswith("Albumin")) - 12.0
    if calc in ("Delta Ratio", "Albumin Corrected Delta Ratio"):
        return (anion_gap(e, calc.startswith("Albumin")) - 12.0) / (24.0 - mEq(e["Bicarbonate"]))
    if calc == "Fibrosis-4 (FIB-4) Index for Liver Fibrosis":
        # MedCalc-Bench gives the count per µL (or the identical per mm^3)
        return fib4(float(e["age"][0]), float(e["Aspartate aminotransferase"][0]), float(e["Alanine aminotransferase"][0]),
                    float(e["Platelet count"][0]))
    if calc == "Free Water Deficit":
        return free_water_deficit(float(e["age"][0]), _female(e), weight_kg(e["weight"]), mEq(e["Sodium"]))
    if calc == "Body Surface Area Calculator":
        return math.sqrt(height_cm(e["height"]) * weight_kg(e["weight"]) / 3600.0)
    if calc == "Ideal Body Weight":
        return ideal_body_weight(height_cm(e["height"]), _female(e))
    if calc == "Adjusted Body Weight":
        return adjusted_body_weight(weight_kg(e["weight"]), height_cm(e["height"]), _female(e))
    if calc == "Creatinine Clearance (Cockcroft-Gault Equation)":
        return cockcroft_gault(float(e["age"][0]), _female(e), weight_kg(e["weight"]), height_cm(e["height"]),
                               creatinine_mg_dl(e["creatinine"]))
    if calc == "LDL Calculated":
        return ldl_friedewald(lipid_mg_dl(e["Total cholesterol"], 386.654),
                              lipid_mg_dl(e["high-density lipoprotein cholesterol"], 386.654),
                              lipid_mg_dl(e["Triglycerides"], 861.338))
    raise KeyError(calc)


def library_answer(calc: str, e: Dict[str, Any]) -> Optional[float]:
    """The repo's hand-written library (tool_calculators.py, the Extract-Solve arm) on the same entities, where
    it covers the calculator; its answer is rounded for display (2 or 3 decimals)."""
    if not lib.has_tool_calculator(calc):
        return None
    return float(lib.compute_tool_answer(calc, {"variables": lib.variables_from_relevant_entities(repr(e))}).answer)


def _num(x: Any, nd: int = 2) -> float:
    return round(float(x), nd)


def variables(calc: str, r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """MedCalc-Bench Relevant Entities for one extracted row, or None when the rule is undefined there or
    the two implementations disagree."""
    age = {"age": [int(r["age"]), "years"]} if "age" in r else {}
    female = r.get("gender") == "F"
    sex_e = {"sex": "Female" if female else "Male"}
    na = lambda: {"Sodium": [_num(r["sodium"]), "mEq/L"]}  # noqa: E731
    ag = lambda: {**na(), "Chloride": [_num(r["chloride"]), "mEq/L"], "Bicarbonate": [_num(r["bicarbonate"]), "mEq/L"]}  # noqa: E731
    hw = lambda: {"weight": [_num(r["weight"], 1), "kg"], "height": [_num(r["height"], 1), "cm"]}  # noqa: E731
    if calc == "CKD-EPI Equations for Glomerular Filtration Rate":
        return {**sex_e, **age, "creatinine": [_num(r["creatinine"]), "mg/dL"]}
    if calc == "Sodium Correction for Hyperglycemia":
        return {"Glucose": [_num(r["glucose"]), "mg/dL"], **na()}
    if calc in ("Delta Gap", "Delta Ratio"):
        v = ag()
    elif calc in ("Albumin Corrected Delta Gap", "Albumin Corrected Delta Ratio"):
        v = {**ag(), "Albumin": [_num(r["albumin"]), "g/dL"]}
    elif calc == "Fibrosis-4 (FIB-4) Index for Liver Fibrosis":
        return {**age, "Alanine aminotransferase": [_num(r["alt"]), "U/L"], "Aspartate aminotransferase": [_num(r["ast"]), "U/L"],
                "Platelet count": [round(float(r["platelet"]) * 1000.0), "µL"]}
    elif calc == "Free Water Deficit":
        return {**age, "weight": [_num(r["weight"], 1), "kg"], **sex_e, **na()}
    elif calc == "Body Surface Area Calculator":
        return hw()
    elif calc == "Ideal Body Weight":
        return {**sex_e, "height": [_num(r["height"], 1), "cm"]}
    elif calc == "Adjusted Body Weight":
        return {**sex_e, **hw()}
    elif calc == "Creatinine Clearance (Cockcroft-Gault Equation)":
        v = {**sex_e, **age, **hw(), "creatinine": [_num(r["creatinine"]), "mg/dL"]}
        bmi = v["weight"][0] / (v["height"][0] / 100.0) ** 2
        return None if 24.9 < bmi < 25.0 else v  # MedCalc-Bench (<= 24.9 normal) and the library (< 25) disagree here
    elif calc == "LDL Calculated":
        return {"Total cholesterol": [_num(r["tc"]), "mg/dL"], "high-density lipoprotein cholesterol": [_num(r["hdl"]), "mg/dL"],
                "Triglycerides": [_num(r["tg"]), "mg/dL"]}
    else:
        raise KeyError(calc)
    if calc.endswith("Delta Ratio") and v["Bicarbonate"][0] == 24.0:
        return None  # 24 - HCO3 is zero
    return v


def candidate(calc: str, r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    v = variables(calc, r)
    if v is None:
        return None
    gold = round(gold_from_entities(calc, v), 5)
    library = library_answer(calc, v)
    if library is not None and abs(library - gold) > LIBRARY_TOLERANCE:
        return None  # the two implementations disagree beyond the library's display rounding
    concept = r.get("concept")
    out = {"calculator": calc, "subject_id": int(r["subject_id"]), "hadm_id": int(r["hadm_id"]), "stay_id": int(r["stay_id"]),
           "gender": r.get("gender"), "variables": v, "gold": gold, "library": library, "concept": None if concept is None else float(concept)}
    out["agrees"] = concept is None or abs(gold - float(concept)) <= LDL_CONCEPT_TOLERANCE
    return out


# ----------------------------------------------------------------------------------------------
# Stage 1: extract
# ----------------------------------------------------------------------------------------------

def extract_from(con: Any, out: Path, limit: int = 0, calculators: Optional[List[str]] = None) -> Dict[str, Any]:
    """Run every calculator's query on an open DuckDB connection and write the agreeing candidates."""
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, Any] = {}
    with out.open("w") as fh:
        for calc in calculators or list(SQL):
            try:
                cur = con.execute(SQL[calc])
            except Exception as exc:  # e.g. no mimiciv_hosp schema in a derived-only DuckDB
                counts[calc] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                continue
            cols = [c[0] for c in cur.description]
            n_rows = n_cand = n_agree = 0
            for row in cur.fetchall():
                n_rows += 1
                c = candidate(calc, {k: v1.as_number(x) for k, x in zip(cols, row)})
                if c is None:
                    continue
                n_cand += 1
                n_agree += int(c["agrees"])
                if c["agrees"] and (limit <= 0 or n_agree <= limit):
                    fh.write(json.dumps(c, ensure_ascii=False) + "\n")
            counts[calc] = {"stays": n_rows, "candidates": n_cand, "agree_with_concept": n_agree}
    try:
        counts["_lipid_itemids"] = [list(map(v1.as_number, r)) for r in con.execute(LIPID_ITEMS_SQL).fetchall()]
    except Exception as exc:
        counts["_lipid_itemids"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    return counts


def extract(db: str, out: Path, limit: int = 0) -> Dict[str, Any]:
    import duckdb  # local to the cluster environment

    con = duckdb.connect(str(Path(db).expanduser()), read_only=True)
    return extract_from(con, out, limit)


# ----------------------------------------------------------------------------------------------
# Stage 2: build (needs the discharge summaries)
# ----------------------------------------------------------------------------------------------

SEX_HEADER = re.compile(r"\bSex:\s*([MF])\b")


def sex_header(note: str) -> Optional[str]:
    m = SEX_HEADER.search(note)
    return m.group(1) if m else None


def to_case(c: Dict[str, Any], note: str, index: int) -> Dict[str, str]:
    calc, gold = c["calculator"], c["gold"]
    lo, hi = round(gold * (1 - TOLERANCE), 5), round(gold * (1 + TOLERANCE), 5)
    if gold < 0:
        lo, hi = hi, lo
    expl = f"Gold from the mimic-code first values of hadm_id {c['hadm_id']} with the MedCalc-Bench rule for {calc}"
    if c["concept"] is not None:
        expl += f"; within {v1.fmt(LDL_CONCEPT_TOLERANCE)} mg/dL of the laboratory-reported calculated LDL {v1.fmt(c['concept'])}"
    return {
        "Note ID": f"{ID_PREFIX}-{c['hadm_id']}-{index}",
        "Row Number": str(index),
        "Patient Note": note,
        "Question": QUESTIONS[calc],
        "Relevant Entities": repr(c["variables"]),
        "Ground Truth Answer": str(gold),
        "Lower Limit": str(lo),
        "Upper Limit": str(hi),
        "Ground Truth Explanation": expl + ".",
        "Calculator Name": calc,
        "Category": CATEGORY[calc],
        "Output Type": "decimal",
        "Note Type": NOTE_TYPE,
    }


def v1_admissions(path: Optional[str]) -> Optional[Dict[int, str]]:
    """hadm_id -> calculator of the v1 cases (from v1's test.jsonl Note IDs `mimic-<hadm>-<i>`)."""
    if not path or not Path(path).exists():
        return None
    out: Dict[int, str] = {}
    for line in Path(path).open():
        case = json.loads(line)
        m = re.match(r"mimic-(\d+)-\d+$", case["Note ID"])
        if m:
            out[int(m.group(1))] = case["Calculator Name"]
    return out


def build(candidates: List[Dict[str, Any]], notes: Dict[int, str], per_calculator: int, seed: int,
          max_note_words: int, v1_hadm: Optional[Dict[int, str]] = None) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    rng = random.Random(seed)
    by_calc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    report: Dict[str, Any] = {"per_calculator": {}, "dropped": Counter()}
    for c in candidates:
        note = notes.get(c["hadm_id"])
        if note is None:
            report["dropped"]["no discharge summary"] += 1
            continue
        note = v1.trim_note(note, max_note_words)
        if not v1.note_supports(c["variables"], note):
            report["dropped"]["value not in note"] += 1
            continue
        by_calc[c["calculator"]].append({**c, "note": note})
    cases: List[Dict[str, str]] = []
    kept_all: List[Dict[str, Any]] = []
    used_hadm: set = set()
    for calc in SQL:
        pool = by_calc.get(calc, [])
        rng.shuffle(pool)
        kept = []
        for c in pool:
            if c["hadm_id"] in used_hadm:
                continue
            kept.append(c)
            used_hadm.add(c["hadm_id"])
            if len(kept) >= per_calculator:
                break
        report["per_calculator"][calc] = {"supported": len(pool), "kept": len(kept)}
        for c in kept:
            cases.append(to_case(c, c["note"], len(cases)))
            kept_all.append(c)
    lengths = sorted(len(c["Patient Note"].split()) for c in cases)
    report["cases"] = len(cases)
    report["calculators"] = sum(1 for v in report["per_calculator"].values() if v["kept"])
    report["median_note_words"] = lengths[len(lengths) // 2] if lengths else 0
    report["dropped"] = dict(report["dropped"])
    sex = Counter()
    for c in kept_all:
        if c["calculator"] in SEX_INPUT:
            h = sex_header(c["note"])
            sex["absent" if h is None else "agree" if h == c.get("gender") else "disagree"] += 1
    report["sex_header_audit"] = {k: sex.get(k, 0) for k in ("agree", "disagree", "absent")}
    if v1_hadm is None:
        report["overlap_with_v1"] = None
    else:
        shared = [c for c in kept_all if c["hadm_id"] in v1_hadm]
        report["overlap_with_v1"] = {
            "v1_cases": len(v1_hadm), "v2_cases_sharing_admission": len(shared),
            "per_calculator": dict(Counter(c["calculator"] for c in shared)),
            "same_calculator_name": sum(1 for c in shared if v1_hadm[c["hadm_id"]] == c["calculator"])}
    return cases, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "build"])
    ap.add_argument("--db", default=v1.DEFAULT_DB)
    ap.add_argument("--notes", default=v1.DEFAULT_NOTES)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--v1-cases", default=DEFAULT_V1_CASES, help="v1 test.jsonl, for the overlap counts in report.json")
    ap.add_argument("--limit", type=int, default=0, help="candidates kept per calculator at extract (0 = all)")
    ap.add_argument("--per-calculator", type=int, default=20)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--max-note-words", type=int, default=1500)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "extract":
        counts = extract(a.db, out / "candidates.jsonl", a.limit)
        (out / "extract_report.json").write_text(json.dumps(counts, indent=1))
        print(json.dumps(counts, indent=1))
        return 0
    candidates = [json.loads(l) for l in (out / "candidates.jsonl").open()]
    notes = v1.load_notes(a.notes, {c["hadm_id"] for c in candidates})
    cases, report = build(candidates, notes, a.per_calculator, a.seed, a.max_note_words, v1_admissions(a.v1_cases))
    with (out / "test.jsonl").open("w") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    (out / "formulas.json").write_text("{}\n")
    assert all(formula_present(c) for c in SQL), "every calculator must resolve in calculator_formulas"
    report["extract"] = json.loads((out / "extract_report.json").read_text()) if (out / "extract_report.json").exists() else None
    report["notes_loaded"] = len(notes)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    (out / "provenance.json").write_text(json.dumps({**v1.SOURCE, "set": "v2", "seed": a.seed, "per_calculator": a.per_calculator,
                                                      "max_note_words": a.max_note_words, "tolerance": TOLERANCE,
                                                      "ldl_concept_tolerance_mg_dl": LDL_CONCEPT_TOLERANCE}, indent=1))
    print(json.dumps({k: report[k] for k in ("cases", "calculators", "median_note_words", "dropped", "overlap_with_v1")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
