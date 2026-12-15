"""MIMIC-IV calculator cases with real discharge summaries (issue #222).

Second-dataset replication track, decision of 20 Oct 2026: a dataset of real clinical notes whose
gold values do not come from a model. Every case is one hospital admission (hadm_id) of an adult
first ICU stay in MIMIC-IV v3.1; the note is the admission's discharge summary from MIMIC-IV-Note
v2.2; the variables are first-ICU-day values from the official mimic-code concept tables
(`mimiciv_derived`, DuckDB build), except the four chemistry calculators (serum osmolality,
corrected calcium, anion gap and albumin-corrected anion gap), which take the first hospital-admission
panel (`hadm_id`); the gold answer is the MedCalc-Bench rule applied to those variables, and for
four scores (SOFA, SIRS, GCS, MELD-Na) it is kept only when it equals the mimic-code concept score
(qSOFA has no concept column, and Charlson reads `mimiciv_derived.charlson` flags directly).

Two stages, because the notes are DUA data that live only on the cluster:

    extract   DuckDB -> datasets/mimic_calc/candidates.jsonl   (gitignored; one row per calculator
              and stay with variables, gold and the concept check)
    build     candidates + discharge.csv.gz -> datasets/mimic_calc/{test.jsonl,formulas.json,report.json}
              (gitignored except report.json and provenance.json, which hold counts only)

The build keeps a case only when every numeric variable value appears verbatim in the discharge
summary (the admission labs and vitals that MIMIC discharge summaries list). Then it samples up to
--per-calculator cases per calculator with a fixed seed.

The filter checks numeric values only (`numeric_values`), so it does not show that the note supports
every calculation. For GCS all three variables are response labels (strings), so the filter passes
every GCS candidate that has a discharge summary; for Charlson the only numeric variable is age, so
the comorbidity flags are not checked against the note. In the committed build (report.json) that is
20 GCS and 20 Charlson cases, 40 of 226. For the other ten calculators every numeric input must be
in the note; their boolean inputs (mechanical ventilation in SOFA, dialysis in MELD Na) are not checked.

Calculator names are the MedCalc-Bench test-set names, so the runner's formula lookup and the
A3 / E4 / E1 prompts behave exactly as on MedCalc-Bench; `formulas.json` is empty for these twelve
calculators (all are in `calculator_formulas.CALCULATOR_FORMULAS`) and exists so the launch script's
EXTRA_CALCULATOR_FORMULAS_PATH convention holds.
"""
from __future__ import annotations

import argparse
import csv
import decimal
import glob
import gzip
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from calculator_formulas import formula_present  # noqa: E402

SOURCE = {
    "clinical": "MIMIC-IV v3.1 (hosp, icu), PhysioNet, credentialed access under the PhysioNet DUA",
    "notes": "MIMIC-IV-Note v2.2 (discharge summaries), PhysioNet, same DUA",
    "concepts": "mimic-code concepts (MIT-LCP/mimic-code, mimiciv_derived schema) built into DuckDB",
    "licence": "PhysioNet Credentialed Health Data License 1.5.0; cases never leave the cluster, "
               "only this script, counts and result CSVs are published",
}
DEFAULT_DB = "/path/to/mimic4.db"
DEFAULT_NOTES = ("/path/to/mimic-iv-note/physionet.org/files/"
                 "mimic-iv-note/2.2/note/discharge.csv.gz")
TOLERANCE = 0.05
NOTE_TYPE = "MIMIC-IV discharge summary (real, de-identified)"

# MedCalc-Bench test-set question text per calculator (verbatim from ncbi/MedCalc-Bench-v1.0); qSOFA is not in
# the test split, so its question follows the same template.
ADMIT = (" You should use the patient's medical values and health status when they were first "
         "admitted to the hospital prior to any treatment.")
QUESTIONS = {
    "Body Mass Index (BMI)": "What is the patient's body mass mass index (BMI)? Your answer should be in terms of kg/m²." + ADMIT,
    "Mean Arterial Pressure (MAP)": "What is patient's mean arterial pressure in mm Hg?" + ADMIT,
    "Anion Gap": "What is the patient's anion gap in terms of mEq/L? " + ADMIT,
    "Albumin Corrected Anion Gap": "What is the patient's albumin corrected anion gap in mEq/L?" + ADMIT,
    "Serum Osmolality": "What is the patient's serum osmolality in terms of mOsm/kg? You may take the alcohol content as 0 mg/dL." + ADMIT,
    "Calcium Correction for Hypoalbuminemia": "Using the Calcium Correction for Hypoalbuminemia formula, what is the patient's corrected calcium in mg/dL? Your may set your normal albumin concentration to be 4 g/dL." + ADMIT,
    "Glasgow Coma Score (GCS)": "What is the patient's Glasgow Coma Score?" + ADMIT,
    "SIRS Criteria": "What are the number of SIRS critiera met by the patient?" + ADMIT,
    "Sequential Organ Failure Assessment (SOFA) Score": "What is the patient's Sequential Organ Failure Assessment (SOFA) Score?",
    "Quick SOFA (qSOFA)": "What is the patient's quick SOFA (qSOFA) score?" + ADMIT,
    "MELD Na (UNOS/OPTN)": "What is the patient's MELD Na (UNOS/OPTN) score?" + ADMIT,
    "Charlson Comorbidity Index (CCI)": "What is the patient's Charlson Comorbidity Index (CCI)?" + ADMIT,
}
CATEGORY = {
    "Body Mass Index (BMI)": "physical", "Mean Arterial Pressure (MAP)": "physical",
    "Anion Gap": "lab test", "Albumin Corrected Anion Gap": "lab test", "Serum Osmolality": "lab test",
    "Calcium Correction for Hypoalbuminemia": "lab test", "Glasgow Coma Score (GCS)": "severity",
    "SIRS Criteria": "diagnosis", "Sequential Organ Failure Assessment (SOFA) Score": "risk",
    "Quick SOFA (qSOFA)": "severity", "MELD Na (UNOS/OPTN)": "lab test",
    "Charlson Comorbidity Index (CCI)": "risk",
}
INTEGER = {"Glasgow Coma Score (GCS)", "SIRS Criteria", "Sequential Organ Failure Assessment (SOFA) Score",
           "Quick SOFA (qSOFA)", "Charlson Comorbidity Index (CCI)"}

GCS_EYES = {4: "spontaneously", 3: "eye opening to verbal command", 2: "eye opening to pain", 1: "no eye opening"}
GCS_VERBAL = {5: "oriented", 4: "confused", 3: "inappropriate words", 2: "incomprehensible sounds", 1: "no verbal response"}
GCS_MOTOR = {6: "obeys commands", 5: "localizes pain", 4: "withdrawal from pain", 3: "flexion to pain",
             2: "extension to pain", 1: "no motor response"}

# ----------------------------------------------------------------------------------------------
# SQL: one query per calculator, first ICU stay of adults, first-ICU-day values from the concepts.
# ----------------------------------------------------------------------------------------------
BASE = """
with base as (
  select d.subject_id, d.hadm_id, d.stay_id, d.gender, d.admission_age as age
  from mimiciv_derived.icustay_detail d
  where d.first_icu_stay and d.first_hosp_stay and d.admission_age >= 18
)
"""
SQL = {
    "Body Mass Index (BMI)": BASE + """
select b.*, h.height, w.weight_admit as weight
from base b join mimiciv_derived.first_day_height h using (stay_id)
join mimiciv_derived.first_day_weight w using (stay_id)
where h.height between 120 and 230 and w.weight_admit between 30 and 300""",
    "Mean Arterial Pressure (MAP)": BASE + """
select b.*, v.sbp, v.dbp from base b join (
  select stay_id, sbp, dbp, row_number() over (partition by stay_id order by charttime) rn
  from mimiciv_derived.vitalsign where sbp is not null and dbp is not null and sbp > dbp) v using (stay_id)
where v.rn = 1""",
    "Anion Gap": BASE + """
select b.*, c.sodium, c.chloride, c.bicarbonate from base b join (
  select hadm_id, sodium, chloride, bicarbonate, row_number() over (partition by hadm_id order by charttime) rn
  from mimiciv_derived.chemistry where sodium is not null and chloride is not null and bicarbonate is not null) c using (hadm_id)
where c.rn = 1""",
    "Albumin Corrected Anion Gap": BASE + """
select b.*, c.sodium, c.chloride, c.bicarbonate, c.albumin from base b join (
  select hadm_id, sodium, chloride, bicarbonate, albumin, row_number() over (partition by hadm_id order by charttime) rn
  from mimiciv_derived.chemistry where sodium is not null and chloride is not null and bicarbonate is not null
  and albumin is not null) c using (hadm_id)
where c.rn = 1""",
    "Serum Osmolality": BASE + """
select b.*, c.sodium, c.bun, c.glucose from base b join (
  select hadm_id, sodium, bun, glucose, row_number() over (partition by hadm_id order by charttime) rn
  from mimiciv_derived.chemistry where sodium is not null and bun is not null and glucose is not null) c using (hadm_id)
where c.rn = 1""",
    "Calcium Correction for Hypoalbuminemia": BASE + """
select b.*, c.calcium, c.albumin from base b join (
  select hadm_id, calcium, albumin, row_number() over (partition by hadm_id order by charttime) rn
  from mimiciv_derived.chemistry where calcium is not null and albumin is not null) c using (hadm_id)
where c.rn = 1""",
    "Glasgow Coma Score (GCS)": BASE + """
select b.*, g.gcs_min, g.gcs_eyes, g.gcs_verbal, g.gcs_motor
from base b join mimiciv_derived.first_day_gcs g using (stay_id)
where g.gcs_unable = 0 and g.gcs_eyes is not null and g.gcs_verbal is not null and g.gcs_motor is not null""",
    "SIRS Criteria": BASE + """
select b.*, v.temperature_min, v.temperature_max, v.heart_rate_max, v.resp_rate_max, l.wbc_min, l.wbc_max, s.sirs as concept
from base b join mimiciv_derived.first_day_vitalsign v using (stay_id)
join mimiciv_derived.first_day_lab l using (stay_id) join mimiciv_derived.sirs s using (stay_id)
where v.temperature_min is not null and v.heart_rate_max is not null and v.resp_rate_max is not null and l.wbc_min is not null""",
    "Quick SOFA (qSOFA)": BASE + """
select b.*, v.sbp_min, v.resp_rate_max, g.gcs_min
from base b join mimiciv_derived.first_day_vitalsign v using (stay_id) join mimiciv_derived.first_day_gcs g using (stay_id)
where v.sbp_min is not null and v.resp_rate_max is not null and g.gcs_min is not null and g.gcs_unable = 0""",
    "Sequential Organ Failure Assessment (SOFA) Score": BASE + """
, win as (select stay_id, icu_intime as t0, icu_intime + interval 24 hour as t1 from mimiciv_derived.icustay_detail)
, vaso as (
  select w.stay_id, max(a.dopamine) dopamine, max(a.dobutamine) dobutamine, max(a.norepinephrine) norepinephrine,
         max(a.epinephrine) epinephrine
  from win w left join mimiciv_derived.vasoactive_agent a on a.stay_id = w.stay_id and a.starttime < w.t1 and a.endtime > w.t0
  group by w.stay_id)
, vent as (
  select w.stay_id, max(case when v.ventilation_status in ('InvasiveVent','Tracheostomy') then 1 else 0 end) ventilated
  from win w left join mimiciv_derived.ventilation v on v.stay_id = w.stay_id and v.starttime < w.t1 and v.endtime > w.t0
  group by w.stay_id)
select b.*, bg.pao2fio2ratio_min, vent.ventilated, l.platelets_min, l.bilirubin_total_max, l.creatinine_max,
       v.mbp_min, g.gcs_min, u.urineoutput, vaso.dopamine, vaso.dobutamine, vaso.norepinephrine, vaso.epinephrine,
       s.sofa as concept
from base b join mimiciv_derived.first_day_sofa s using (stay_id)
join mimiciv_derived.first_day_bg_art bg using (stay_id) join mimiciv_derived.first_day_lab l using (stay_id)
join mimiciv_derived.first_day_vitalsign v using (stay_id) join mimiciv_derived.first_day_gcs g using (stay_id)
join mimiciv_derived.first_day_urine_output u using (stay_id) join vaso using (stay_id) join vent using (stay_id)
where bg.pao2fio2ratio_min is not null and l.platelets_min is not null and l.bilirubin_total_max is not null
  and l.creatinine_max is not null and v.mbp_min is not null and g.gcs_min is not null and g.gcs_unable = 0
  and u.urineoutput is not null""",
    "MELD Na (UNOS/OPTN)": BASE + """
select b.*, m.creatinine_max, m.bilirubin_total_max, m.inr_max, m.sodium_min, m.rrt, m.meld as concept
from base b join mimiciv_derived.meld m using (stay_id)
where m.creatinine_max is not null and m.bilirubin_total_max is not null and m.inr_max is not null and m.sodium_min is not null""",
    "Charlson Comorbidity Index (CCI)": BASE + """
select b.*, c.* exclude (subject_id, hadm_id), c.charlson_comorbidity_index as concept
from base b join mimiciv_derived.charlson c using (hadm_id)""",
}

# ----------------------------------------------------------------------------------------------
# Rules (MedCalc-Bench definitions) and variable formatting
# ----------------------------------------------------------------------------------------------

def fmt(v: float, nd: int = 2) -> str:
    s = f"{float(v):.{nd}f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


def sofa_points(r: Dict[str, Any]) -> Dict[str, int]:
    pf, vent = r["pao2fio2ratio_min"], bool(r.get("ventilated"))
    if pf >= 400: resp = 0
    elif pf >= 300: resp = 1
    elif pf >= 200 or not vent: resp = 2
    elif pf >= 100: resp = 3
    else: resp = 4
    pl = r["platelets_min"]
    coag = 0 if pl >= 150 else 1 if pl >= 100 else 2 if pl >= 50 else 3 if pl >= 20 else 4
    bi = r["bilirubin_total_max"]
    liver = 0 if bi < 1.2 else 1 if bi < 2.0 else 2 if bi < 6.0 else 3 if bi < 12.0 else 4
    dop, dob = r.get("dopamine") or 0.0, r.get("dobutamine") or 0.0
    nor, epi = r.get("norepinephrine") or 0.0, r.get("epinephrine") or 0.0
    if dop > 15 or epi > 0.1 or nor > 0.1: cv = 4
    elif dop > 5 or (0 < epi <= 0.1) or (0 < nor <= 0.1): cv = 3
    elif dop > 0 or dob > 0: cv = 2
    elif r["mbp_min"] < 70: cv = 1
    else: cv = 0
    g = r["gcs_min"]
    cns = 0 if g == 15 else 1 if g >= 13 else 2 if g >= 10 else 3 if g >= 6 else 4
    cr, uo = r["creatinine_max"], r["urineoutput"]
    renal = 0 if cr < 1.2 else 1 if cr < 2.0 else 2 if cr < 3.5 else 3 if cr < 5.0 else 4
    if uo < 200: renal = max(renal, 4)
    elif uo < 500: renal = max(renal, 3)
    return {"respiration": resp, "coagulation": coag, "liver": liver, "cardiovascular": cv, "cns": cns, "renal": renal}


def sirs_variables(r: Dict[str, Any]) -> Dict[str, Any]:
    temp = r["temperature_max"] if r["temperature_max"] > 38 else r["temperature_min"]
    wbc = r["wbc_max"] if r["wbc_max"] > 12 else r["wbc_min"]
    return {"Temperature": [round(temp, 1), "degrees celsius"],
            "Heart Rate or Pulse": [float(r["heart_rate_max"]), "beats per minute"],
            "respiratory rate": [float(r["resp_rate_max"]), "breaths per minute"],
            "White blood cell count": [round(wbc * 1000.0, 1), "mm^3"]}


def sirs_points(v: Dict[str, Any]) -> int:
    t, hr, rr, wbc = v["Temperature"][0], v["Heart Rate or Pulse"][0], v["respiratory rate"][0], v["White blood cell count"][0]
    return int(t > 38 or t < 36) + int(hr > 90) + int(rr > 20) + int(wbc > 12000 or wbc < 4000)


def meld_na(cr: float, bili: float, inr: float, na: float, dialysis: bool) -> float:
    cr = 4.0 if dialysis else min(max(cr, 1.0), 4.0)
    bili, inr = max(bili, 1.0), max(inr, 1.0)
    meld_i = round(10 * (0.957 * math.log(cr) + 0.378 * math.log(bili) + 1.120 * math.log(inr) + 0.643), 1)
    if meld_i > 11:
        na = min(max(na, 125.0), 137.0)
        meld_i = meld_i + 1.32 * (137 - na) - 0.033 * meld_i * (137 - na)
    return min(round(meld_i), 40)


CHARLSON_KEYS = {
    "myocardial_infarct": "Myocardial infarction", "congestive_heart_failure": "Congestive Heart Failure",
    "peripheral_vascular_disease": "Peripheral vascular disease", "cerebrovascular_disease": "Cerebrovascular Accident",
    "dementia": "Dementia", "chronic_pulmonary_disease": "Chronic Pulmonary Disease",
    "rheumatic_disease": "Connective tissue disease", "peptic_ulcer_disease": "Peptic ulcer disease",
    "paraplegia": "Hemiplegia", "renal_disease": "Moderate to severe Chronic Kidney Disease", "aids": "AIDS",
}


def charlson_variables(r: Dict[str, Any]) -> Dict[str, Any]:
    v: Dict[str, Any] = {"age": [int(r["age"]), "years"]}
    for col, key in CHARLSON_KEYS.items():
        v[key] = bool(r[col])
    v["Liver disease severity"] = ("moderate to severe" if r["severe_liver_disease"] else
                                   "mild" if r["mild_liver_disease"] else "none")
    v["Diabetes mellitus"] = ("end-organ damage" if r["diabetes_with_cc"] else
                              "uncomplicated" if r["diabetes_without_cc"] else "none")
    # mimic-code's malignant_cancer covers solid tumours, leukaemia and lymphoma together (2 points each
    # in the index); it is reported as a localized solid tumour and the two haematological flags as False.
    v["Solid tumor"] = ("metastatic" if r["metastatic_solid_tumor"] else
                        "localized" if r["malignant_cancer"] else "none")
    v["Leukemia"] = False
    v["Lymphoma"] = False
    return v


def charlson_points(v: Dict[str, Any]) -> int:
    age = v["age"][0]
    pts = 0 if age < 50 else 1 if age < 60 else 2 if age < 70 else 3 if age < 80 else 4
    one = ["Myocardial infarction", "Congestive Heart Failure", "Peripheral vascular disease", "Cerebrovascular Accident",
           "Dementia", "Chronic Pulmonary Disease", "Connective tissue disease", "Peptic ulcer disease"]
    pts += sum(int(bool(v[k])) for k in one)
    pts += {"none": 0, "mild": 1, "moderate to severe": 3}[v["Liver disease severity"]]
    pts += 2 * int(bool(v["Hemiplegia"])) + 2 * int(bool(v["Moderate to severe Chronic Kidney Disease"]))
    pts += {"none": 0, "uncomplicated": 1, "end-organ damage": 2}[v["Diabetes mellitus"]]
    pts += {"none": 0, "localized": 2, "metastatic": 6}[v["Solid tumor"]]
    pts += 2 * int(bool(v["Leukemia"])) + 2 * int(bool(v["Lymphoma"])) + 6 * int(bool(v["AIDS"]))
    return pts


def candidate(calc: str, r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Variables (MedCalc-Bench entity format), gold, and the concept score where one exists."""
    concept = r.get("concept")
    if calc == "Body Mass Index (BMI)":
        v = {"height": [round(r["height"], 1), "cm"], "weight": [round(r["weight"], 1), "kg"]}
        gold = v["weight"][0] / (v["height"][0] / 100) ** 2
    elif calc == "Mean Arterial Pressure (MAP)":
        v = {"Systolic Blood Pressure": [float(r["sbp"]), "mm hg"], "Diastolic Blood Pressure": [float(r["dbp"]), "mm hg"]}
        gold = (2 * v["Diastolic Blood Pressure"][0] + v["Systolic Blood Pressure"][0]) / 3
    elif calc == "Anion Gap":
        v = {"Sodium": [float(r["sodium"]), "mEq/L"], "Chloride": [float(r["chloride"]), "mEq/L"],
             "Bicarbonate": [float(r["bicarbonate"]), "mEq/L"]}
        gold = v["Sodium"][0] - (v["Chloride"][0] + v["Bicarbonate"][0])
    elif calc == "Albumin Corrected Anion Gap":
        v = {"Sodium": [float(r["sodium"]), "mEq/L"], "Chloride": [float(r["chloride"]), "mEq/L"],
             "Bicarbonate": [float(r["bicarbonate"]), "mEq/L"], "Albumin": [float(r["albumin"]), "g/dL"]}
        gold = v["Sodium"][0] - (v["Chloride"][0] + v["Bicarbonate"][0]) + 2.5 * (4.0 - v["Albumin"][0])
    elif calc == "Serum Osmolality":
        v = {"Sodium": [float(r["sodium"]), "mEq/L"], "Blood Urea Nitrogen (BUN)": [float(r["bun"]), "mg/dL"],
             "Glucose": [float(r["glucose"]), "mg/dL"]}
        gold = 2 * v["Sodium"][0] + v["Blood Urea Nitrogen (BUN)"][0] / 2.8 + v["Glucose"][0] / 18
    elif calc == "Calcium Correction for Hypoalbuminemia":
        v = {"Albumin": [float(r["albumin"]), "g/dL"], "Calcium": [float(r["calcium"]), "mg/dL"]}
        gold = 0.8 * (4.0 - v["Albumin"][0]) + v["Calcium"][0]
    elif calc == "Glasgow Coma Score (GCS)":
        e, vb, m = int(r["gcs_eyes"]), int(r["gcs_verbal"]), int(r["gcs_motor"])
        if e not in GCS_EYES or vb not in GCS_VERBAL or m not in GCS_MOTOR:
            return None
        v = {"Best eye response": GCS_EYES[e], "Best verbal response": GCS_VERBAL[vb], "Best motor response": GCS_MOTOR[m]}
        gold, concept = e + vb + m, int(r["gcs_min"])
    elif calc == "SIRS Criteria":
        v = sirs_variables(r)
        gold = sirs_points(v)
    elif calc == "Quick SOFA (qSOFA)":
        v = {"Systolic Blood Pressure": [float(r["sbp_min"]), "mm Hg"], "Respiratory Rate": [float(r["resp_rate_max"]), "breaths per minute"],
             "Glasgow Coma Score": int(r["gcs_min"])}
        gold = int(r["sbp_min"] <= 100) + int(r["resp_rate_max"] >= 22) + int(r["gcs_min"] < 15)
    elif calc == "Sequential Organ Failure Assessment (SOFA) Score":
        pts = sofa_points(r)
        v = {"PaO2/FiO2 ratio": [round(r["pao2fio2ratio_min"], 1), "mm Hg"], "On mechanical ventilation": bool(r.get("ventilated")),
             "Platelet count": [round(r["platelets_min"] * 1000), "µL"], "Glasgow Coma Score": int(r["gcs_min"]),
             "Bilirubin": [round(r["bilirubin_total_max"], 1), "mg/dL"], "Mean Arterial Pressure": [round(r["mbp_min"], 1), "mm Hg"],
             "DOPamine": [round(r.get("dopamine") or 0.0, 2), "mcg/kg/min"], "DOBUTamine": [round(r.get("dobutamine") or 0.0, 2), "mcg/kg/min"],
             "norEPINEPHrine": [round(r.get("norepinephrine") or 0.0, 3), "mcg/kg/min"], "EPINEPHrine": [round(r.get("epinephrine") or 0.0, 3), "mcg/kg/min"],
             "creatinine": [round(r["creatinine_max"], 1), "mg/dL"], "Urine Output": [round(r["urineoutput"]), "mL/day"]}
        gold = sum(pts.values())
    elif calc == "MELD Na (UNOS/OPTN)":
        v = {"creatinine": [round(r["creatinine_max"], 1), "mg/dL"], "Bilirubin": [round(r["bilirubin_total_max"], 1), "mg/dL"],
             "international normalized ratio": round(r["inr_max"], 1), "Sodium": [float(r["sodium_min"]), "mEq/L"],
             "Dialysis at least twice in the past week": bool(r.get("rrt")),
             "Continuous veno-venous hemodialysis for ≥24 hours in the past week": False}
        gold = meld_na(v["creatinine"][0], v["Bilirubin"][0], v["international normalized ratio"], v["Sodium"][0], bool(r.get("rrt")))
    elif calc == "Charlson Comorbidity Index (CCI)":
        v = charlson_variables(r)
        gold = charlson_points(v)
    else:
        raise KeyError(calc)
    gold = int(gold) if calc in INTEGER else round(float(gold), 2)
    out = {"calculator": calc, "subject_id": int(r["subject_id"]), "hadm_id": int(r["hadm_id"]), "stay_id": int(r["stay_id"]),
           "variables": v, "gold": gold, "concept": None if concept is None else float(concept)}
    out["agrees"] = concept is None or abs(float(gold) - float(concept)) < 0.5
    return out


# ----------------------------------------------------------------------------------------------
# Stage 1: extract
# ----------------------------------------------------------------------------------------------

def as_number(x: Any) -> Any:
    """DuckDB returns DECIMAL columns as decimal.Decimal; the rules work in float."""
    return float(x) if isinstance(x, decimal.Decimal) else x


def extract(db: str, out: Path, limit: int) -> Dict[str, Any]:
    import duckdb  # local to the cluster environment

    con = duckdb.connect(str(Path(db).expanduser()), read_only=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, Dict[str, int]] = {}
    with out.open("w") as fh:
        for calc, sql in SQL.items():
            cur = con.execute(sql)
            cols = [c[0] for c in cur.description]
            n_rows = n_cand = n_agree = 0
            for row in cur.fetchall():
                n_rows += 1
                c = candidate(calc, {k: as_number(x) for k, x in zip(cols, row)})
                if c is None:
                    continue
                n_cand += 1
                n_agree += int(c["agrees"])
                if c["agrees"] and (limit <= 0 or n_agree <= limit):
                    fh.write(json.dumps(c, ensure_ascii=False) + "\n")
            counts[calc] = {"stays": n_rows, "candidates": n_cand, "agree_with_concept": n_agree}
    return counts


# ----------------------------------------------------------------------------------------------
# Stage 2: build (needs the discharge summaries)
# ----------------------------------------------------------------------------------------------

def numeric_values(variables: Dict[str, Any]) -> List[float]:
    vals = []
    for val in variables.values():
        if isinstance(val, list) and val and isinstance(val[0], (int, float)):
            vals.append(float(val[0]))
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            vals.append(float(val))
    return vals


def value_in_note(value: float, note: str) -> bool:
    """The number as written (1.2, 1.20, 12 for 12.0; 10500 also as 10.5 for cell counts) with no digit on either side."""
    forms = {fmt(value, 2), fmt(value, 1), f"{value:.1f}", f"{value:.2f}"}
    if float(value).is_integer():
        forms.add(str(int(value)))
    if value >= 1000 and float(value).is_integer():
        forms.add(fmt(value / 1000.0, 1))
    return any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d])", note) for f in forms)


def note_supports(variables: Dict[str, Any], note: str) -> bool:
    return all(value_in_note(v, note) for v in numeric_values(variables))


def load_notes(path: str, hadm_ids: Iterable[int]) -> Dict[int, str]:
    """Discharge summaries for the wanted admissions from one file or a glob of shards (a BigQuery
    export writes discharge-000000000000.csv.gz, ...); PhysioNet's file and BigQuery's export share
    the columns note_id, subject_id, hadm_id, note_type, note_seq, charttime, storetime, text."""
    wanted = set(int(h) for h in hadm_ids)
    notes: Dict[int, str] = {}
    paths = sorted(glob.glob(path)) if any(ch in path for ch in "*?[") else [path]
    if not paths:
        raise FileNotFoundError(path)
    for p in paths:
        opener = gzip.open if str(p).endswith(".gz") else open
        with opener(p, "rt", newline="") as fh:
            try:
                for row in csv.DictReader(fh):
                    h = int(row["hadm_id"]) if row.get("hadm_id") else None
                    if h in wanted and h not in notes:
                        notes[h] = row["text"]
            except EOFError:
                # a still-downloading .gz ends mid-stream; what was read is usable for a dry run
                print(f"warning: {p} is truncated; {len(notes)} matching notes read so far", file=sys.stderr)
    return notes


def trim_note(note: str, max_words: int) -> str:
    """Keep the summary up to the hospital course when it exceeds max_words (the admission data come first)."""
    if max_words <= 0 or len(note.split()) <= max_words:
        return note
    m = re.search(r"\n\s*Brief Hospital Course:", note)
    head = note[: m.start()] if m else note
    words = head.split()
    return head if len(words) <= max_words else " ".join(words[:max_words])


def to_case(c: Dict[str, Any], note: str, index: int) -> Dict[str, str]:
    calc, gold = c["calculator"], c["gold"]
    integer = calc in INTEGER
    lo, hi = (gold, gold) if integer else (round(gold * (1 - TOLERANCE), 2), round(gold * (1 + TOLERANCE), 2))
    if not integer and gold < 0:
        lo, hi = hi, lo
    return {
        "Note ID": f"mimic-{c['hadm_id']}-{index}",
        "Row Number": str(index),
        "Patient Note": note,
        "Question": QUESTIONS[calc],
        "Relevant Entities": repr(c["variables"]),
        "Ground Truth Answer": str(gold),
        "Lower Limit": str(lo),
        "Upper Limit": str(hi),
        "Ground Truth Explanation": (f"Gold from the mimic-code first-ICU-day values of hadm_id {c['hadm_id']} with the "
                                     f"MedCalc-Bench rule for {calc}" + ("" if c["concept"] is None else
                                     f"; equals the mimic-code concept score {fmt(c['concept'])}") + "."),
        "Calculator Name": calc,
        "Category": CATEGORY[calc],
        "Output Type": "integer" if integer else "decimal",
        "Note Type": NOTE_TYPE,
    }


def build(candidates: List[Dict[str, Any]], notes: Dict[int, str], per_calculator: int, seed: int,
          max_note_words: int) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    rng = random.Random(seed)
    by_calc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    report: Dict[str, Any] = {"per_calculator": {}, "dropped": Counter()}
    for c in candidates:
        note = notes.get(c["hadm_id"])
        if note is None:
            report["dropped"]["no discharge summary"] += 1
            continue
        note = trim_note(note, max_note_words)
        if not note_supports(c["variables"], note):
            report["dropped"]["value not in note"] += 1
            continue
        by_calc[c["calculator"]].append({**c, "note": note})
    cases: List[Dict[str, str]] = []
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
    lengths = sorted(len(c["Patient Note"].split()) for c in cases)
    report["cases"] = len(cases)
    report["calculators"] = sum(1 for v in report["per_calculator"].values() if v["kept"])
    report["median_note_words"] = lengths[len(lengths) // 2] if lengths else 0
    report["dropped"] = dict(report["dropped"])
    return cases, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "build"])
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--notes", default=DEFAULT_NOTES)
    ap.add_argument("--out", default="datasets/mimic_calc")
    ap.add_argument("--limit", type=int, default=2000, help="candidates kept per calculator at extract (0 = all)")
    ap.add_argument("--per-calculator", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261020)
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
    notes = load_notes(a.notes, {c["hadm_id"] for c in candidates})
    cases, report = build(candidates, notes, a.per_calculator, a.seed, a.max_note_words)
    with (out / "test.jsonl").open("w") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    (out / "formulas.json").write_text("{}\n")
    assert all(formula_present(c) for c in SQL), "every calculator must resolve in calculator_formulas"
    report["extract"] = json.loads((out / "extract_report.json").read_text()) if (out / "extract_report.json").exists() else None
    report["notes_loaded"] = len(notes)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    (out / "provenance.json").write_text(json.dumps({**SOURCE, "seed": a.seed, "per_calculator": a.per_calculator,
                                                      "max_note_words": a.max_note_words, "tolerance": TOLERANCE}, indent=1))
    print(json.dumps({k: report[k] for k in ("cases", "calculators", "median_note_words", "dropped")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
