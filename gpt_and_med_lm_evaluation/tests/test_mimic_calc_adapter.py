"""Rules, note-support filter and case format of adapters/mimic_calc_adapter.py (no MIMIC data needed)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adapters import mimic_calc_adapter as m  # noqa: E402
from calculator_formulas import formula_present  # noqa: E402

SOFA_ROW = dict(subject_id=1, hadm_id=2, stay_id=3, pao2fio2ratio_min=250.0, ventilated=0, platelets_min=120.0,
                bilirubin_total_max=0.8, mbp_min=65.0, gcs_min=14, creatinine_max=1.5, urineoutput=900.0,
                dopamine=None, dobutamine=None, norepinephrine=None, epinephrine=None, concept=6.0)


def test_sofa_points_follow_the_medcalc_bench_bands():
    pts = m.sofa_points(SOFA_ROW)
    assert pts == {"respiration": 2, "coagulation": 1, "liver": 0, "cardiovascular": 1, "cns": 1, "renal": 1}
    pressor = {**SOFA_ROW, "norepinephrine": 0.2}
    assert m.sofa_points(pressor)["cardiovascular"] == 4
    low_uo = {**SOFA_ROW, "urineoutput": 150.0}
    assert m.sofa_points(low_uo)["renal"] == 4
    vent = {**SOFA_ROW, "pao2fio2ratio_min": 150.0, "ventilated": 1}
    assert m.sofa_points(vent)["respiration"] == 3
    assert m.sofa_points({**vent, "ventilated": 0})["respiration"] == 2


def test_sofa_candidate_keeps_only_agreement_with_the_concept_score():
    c = m.candidate("Sequential Organ Failure Assessment (SOFA) Score", SOFA_ROW)
    assert c["gold"] == 6 and c["agrees"]
    assert c["variables"]["Platelet count"] == [120000, "µL"]
    assert not m.candidate("Sequential Organ Failure Assessment (SOFA) Score", {**SOFA_ROW, "concept": 7.0})["agrees"]


def test_sirs_uses_the_scoring_extreme_and_cells_per_mm3():
    v = m.sirs_variables(dict(temperature_min=36.5, temperature_max=38.4, heart_rate_max=95, resp_rate_max=24,
                              wbc_min=5.0, wbc_max=13.2))
    assert v["Temperature"][0] == 38.4 and v["White blood cell count"][0] == 13200.0
    assert m.sirs_points(v) == 4


def test_meld_na_matches_the_unos_worked_example():
    # MedCalc-Bench test case: Cr 3.16, bili 2.11, INR 1.26, Na 137 -> 22.9 -> 23 (the rule reproduces all 20 test-set golds within 1)
    assert m.meld_na(3.16, 2.11, 1.26, 137.0, False) == 23
    assert m.meld_na(0.5, 0.4, 0.9, 140.0, False) == 6  # floors at 1.0
    assert m.meld_na(2.0, 3.0, 2.0, 120.0, True) <= 40


def test_charlson_round_trip_against_the_concept_index():
    row = dict(subject_id=1, hadm_id=2, stay_id=3, age=72, myocardial_infarct=1, congestive_heart_failure=0,
               peripheral_vascular_disease=0, cerebrovascular_disease=0, dementia=0, chronic_pulmonary_disease=1,
               rheumatic_disease=0, peptic_ulcer_disease=0, mild_liver_disease=0, severe_liver_disease=0,
               diabetes_without_cc=0, diabetes_with_cc=1, paraplegia=0, renal_disease=1, malignant_cancer=0,
               metastatic_solid_tumor=0, aids=0, concept=9.0)
    c = m.candidate("Charlson Comorbidity Index (CCI)", row)
    assert c["gold"] == 3 + 1 + 1 + 2 + 2 == 9 and c["agrees"]
    assert c["variables"]["Diabetes mellitus"] == "end-organ damage"


def test_gcs_components_become_the_benchmark_labels():
    c = m.candidate("Glasgow Coma Score (GCS)", dict(subject_id=1, hadm_id=2, stay_id=3, gcs_min=11, gcs_eyes=3, gcs_verbal=4, gcs_motor=4))
    assert c["gold"] == 11 and c["agrees"]
    assert c["variables"] == {"Best eye response": "eye opening to verbal command", "Best verbal response": "confused",
                              "Best motor response": "withdrawal from pain"}


def test_equation_gold_and_band():
    c = m.candidate("Serum Osmolality", dict(subject_id=1, hadm_id=2, stay_id=3, sodium=140.0, bun=28.0, glucose=180.0))
    assert c["gold"] == 300.0
    case = m.to_case(c, "note", 0)
    assert (case["Lower Limit"], case["Upper Limit"]) == ("285.0", "315.0") and case["Output Type"] == "decimal"
    ag = m.candidate("Anion Gap", dict(subject_id=1, hadm_id=2, stay_id=3, sodium=140.0, chloride=104.0, bicarbonate=24.0))
    assert ag["gold"] == 12.0


def test_note_support_requires_every_number_as_written():
    note = "Admission labs: Na-140 Cl-104 HCO3-24 Creat-1.2 WBC-13.2\nVS: BP 110/70 HR 95"
    assert m.note_supports({"Sodium": [140.0, "mEq/L"], "Chloride": [104.0, "mEq/L"], "Bicarbonate": [24.0, "mEq/L"]}, note)
    assert m.note_supports({"White blood cell count": [13200.0, "mm^3"]}, note)
    assert not m.note_supports({"Sodium": [14.0, "mEq/L"]}, note)
    assert not m.note_supports({"Glucose": [180.0, "mg/dL"]}, note)


def test_build_filters_samples_and_formats(tmp_path):
    cands = [dict(calculator="Anion Gap", subject_id=i, hadm_id=100 + i, stay_id=200 + i, gold=12.0, concept=None, agrees=True,
                  variables={"Sodium": [140.0, "mEq/L"], "Chloride": [104.0, "mEq/L"], "Bicarbonate": [24.0, "mEq/L"]})
             for i in range(5)]
    notes = {100 + i: "Na-140 Cl-104 HCO3-24 Brief Hospital Course: long" for i in range(4)}
    notes[103] = "Na-141 Cl-104 HCO3-24"
    cases, report = m.build(cands, notes, per_calculator=2, seed=1, max_note_words=0)
    assert len(cases) == 2 and report["dropped"] == {"no discharge summary": 1, "value not in note": 1}
    assert report["per_calculator"]["Anion Gap"] == {"supported": 3, "kept": 2}
    assert cases[0]["Note Type"] == m.NOTE_TYPE and cases[0]["Calculator Name"] == "Anion Gap"


def test_duckdb_decimals_are_coerced():
    import decimal
    assert m.as_number(decimal.Decimal("1.20")) == 1.2 and m.as_number(7) == 7 and m.as_number(None) is None


def test_load_notes_reads_one_file_or_sharded_exports(tmp_path):
    import gzip
    header = "note_id,subject_id,hadm_id,note_type,note_seq,charttime,storetime,text\n"
    for i, (h, txt) in enumerate([(101, "first"), (102, "second")]):
        with gzip.open(tmp_path / f"discharge-{i:012d}.csv.gz", "wt") as fh:
            fh.write(header + f"n{i},1,{h},DS,1,2100-01-01,2100-01-01,{txt}\n")
    notes = m.load_notes(str(tmp_path / "discharge-*.csv.gz"), [101, 102, 103])
    assert notes == {101: "first", 102: "second"}
    assert m.load_notes(str(tmp_path / "discharge-000000000000.csv.gz"), [101]) == {101: "first"}


def test_every_calculator_resolves_in_the_formula_table():
    for calc in m.SQL:
        assert formula_present(calc), calc
        assert calc in m.QUESTIONS and calc in m.CATEGORY
