"""adapters/mimic_calc_v2_adapter.py: SQL, rules, extract on a synthetic DuckDB, note filter, build, and the
MedCalc-Bench gold-reproduction gate (no MIMIC data needed)."""
import ast
import csv
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from adapters import mimic_calc_adapter as v1  # noqa: E402
from adapters import mimic_calc_v2_adapter as m  # noqa: E402
from calculator_formulas import CALCULATOR_FORMULAS, canonical_formula_name, formula_present  # noqa: E402

V2 = list(m.SQL)
TEST_SPLIT_CSV = ROOT / "datasets" / "generated" / "medcalc_bench" / "test_all.csv"


# ---------------------------------------------------------------- calculator set

def test_thirteen_calculators_resolve_in_the_formula_table_and_are_new():
    assert len(V2) == 13
    for calc in V2:
        assert formula_present(calc), calc
        assert canonical_formula_name(calc) in CALCULATOR_FORMULAS, calc
        assert calc in m.QUESTIONS and calc in m.CATEGORY
    assert not set(V2) & set(v1.SQL)
    assert "MDRD GFR Equation" not in V2  # race coefficient


def test_questions_end_with_the_admission_sentence():
    for calc in V2:
        assert m.QUESTIONS[calc].endswith(v1.ADMIT), calc


def test_sql_builds_for_every_calculator():
    expect = {
        "CKD-EPI Equations for Glomerular Filtration Rate": ["mimiciv_derived.chemistry"],
        "Sodium Correction for Hyperglycemia": ["mimiciv_derived.chemistry"],
        "Delta Gap": ["mimiciv_derived.chemistry"], "Delta Ratio": ["mimiciv_derived.chemistry"],
        "Albumin Corrected Delta Gap": ["albumin is not null"], "Albumin Corrected Delta Ratio": ["albumin is not null"],
        "Fibrosis-4 (FIB-4) Index for Liver Fibrosis": ["mimiciv_derived.enzyme", "mimiciv_derived.complete_blood_count"],
        "Free Water Deficit": ["first_day_weight", "chemistry"],
        "Body Surface Area Calculator": ["first_day_height", "first_day_weight"],
        "Ideal Body Weight": ["first_day_height"], "Adjusted Body Weight": ["first_day_height", "first_day_weight"],
        "Creatinine Clearance (Cockcroft-Gault Equation)": ["first_day_height", "first_day_weight", "chemistry"],
        "LDL Calculated": ["mimiciv_hosp.labevents", "mimiciv_hosp.d_labitems", "Cholesterol, LDL, Calculated"],
    }
    for calc, sql in m.SQL.items():
        assert sql.startswith(v1.BASE) and "first_icu_stay" in sql, calc
        for frag in expect[calc]:
            assert frag in sql, (calc, frag)


# ---------------------------------------------------------------- rules

def test_rules_reproduce_medcalc_bench_worked_rows():
    # one MedCalc-Bench-Verified test row per own-rule calculator (entities and Ground Truth Answer verbatim)
    rows = [
        ("CKD-EPI Equations for Glomerular Filtration Rate", {'sex': 'Male', 'age': [61, 'years'], 'creatinine': [676.0, 'µmol/L']}, 7.45479),
        ("Adjusted Body Weight", {'sex': 'Female', 'weight': [80.0, 'kg'], 'height': [168.0, 'cm']}, 67.77564),
        ("Ideal Body Weight", {'sex': 'Male', 'height': [158.0, 'cm']}, 55.07095),
        ("Fibrosis-4 (FIB-4) Index for Liver Fibrosis", {'age': [47, 'years'], 'Alanine aminotransferase': [309.0, 'U/L'],
                                                         'Aspartate aminotransferase': [213.0, 'U/L'], 'Platelet count': [149000.0, 'µL']}, 3.82219),
        ("LDL Calculated", {'Total cholesterol': [182.0, 'mg/dL'], 'high-density lipoprotein cholesterol': [39.0, 'mg/dL'],
                            'Triglycerides': [196.0, 'mg/dL']}, 103.8),
        ("Delta Gap", {'Chloride': [108.0, 'mEq/L'], 'Bicarbonate': [4.6, 'mEq/L'], 'Sodium': [139.0, 'mEq/L']}, 14.4),
        ("Sodium Correction for Hyperglycemia", {'Glucose': [169.0, 'mg/dL'], 'Sodium': [107.0, 'mEq/L']}, 108.656),
    ]
    for calc, e, gt in rows:
        assert m.gold_from_entities(calc, e) == pytest.approx(gt, rel=1e-3), calc


def test_ckd_epi_uses_the_published_kappa_and_alpha():
    # below kappa only the alpha term applies, above it only the -1.200 term
    assert m.ckd_epi_2021(0.7, 0, True) == pytest.approx(142 * 1.012)
    assert m.ckd_epi_2021(0.9, 0, False) == pytest.approx(142)
    assert m.ckd_epi_2021(0.45, 40, False) == pytest.approx(142 * 0.5 ** -0.302 * 0.9938 ** 40)
    assert m.ckd_epi_2021(1.8, 40, False) == pytest.approx(142 * 2.0 ** -1.2 * 0.9938 ** 40)


def test_undefined_or_ambiguous_rows_are_excluded():
    row = dict(subject_id=1, hadm_id=2, stay_id=3, gender="M", age=50, sodium=140.0, chloride=100.0, bicarbonate=24.0, albumin=3.0)
    assert m.candidate("Delta Ratio", row) is None
    assert m.candidate("Albumin Corrected Delta Ratio", row) is None
    assert m.candidate("Delta Gap", row)["gold"] == 4.0
    # BMI 24.95: MedCalc-Bench says overweight, the library says normal -> excluded
    crcl = dict(subject_id=1, hadm_id=2, stay_id=3, gender="M", age=50, height=200.0, weight=99.8, creatinine=1.0)
    assert m.candidate("Creatinine Clearance (Cockcroft-Gault Equation)", crcl) is None
    assert m.candidate("Creatinine Clearance (Cockcroft-Gault Equation)", {**crcl, "weight": 100.4}) is not None


def test_ldl_is_kept_only_near_the_laboratory_calculated_ldl():
    row = dict(subject_id=1, hadm_id=2, stay_id=3, gender="F", age=60, tc=200.0, hdl=50.0, tg=152.0, concept=120.0)
    c = m.candidate("LDL Calculated", row)
    assert c["gold"] == pytest.approx(119.6) and c["agrees"]
    assert not m.candidate("LDL Calculated", {**row, "concept": 118.0})["agrees"]


def test_variables_use_the_benchmark_entity_names_and_units():
    r = dict(subject_id=1, hadm_id=2, stay_id=3, gender="F", age=70.0, platelet=150.0, ast=80.0, alt=64.0)
    v = m.variables("Fibrosis-4 (FIB-4) Index for Liver Fibrosis", r)
    assert v == {"age": [70, "years"], "Alanine aminotransferase": [64.0, "U/L"], "Aspartate aminotransferase": [80.0, "U/L"],
                 "Platelet count": [150000, "µL"]}
    v = m.variables("Free Water Deficit", dict(r, weight=60.0, sodium=150.0))
    assert v["sex"] == "Female" and v["Sodium"] == [150.0, "mEq/L"] and v["weight"] == [60.0, "kg"]
    assert m.gold_from_entities("Free Water Deficit", v) == pytest.approx(0.45 * 60 * (150 / 140 - 1), abs=0.01)


# ---------------------------------------------------------------- extract on a tiny DuckDB

def make_db():
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect(":memory:")
    con.execute("create schema mimiciv_derived; create schema mimiciv_hosp;")
    con.execute("""create table mimiciv_derived.icustay_detail (subject_id int, hadm_id int, stay_id int, gender varchar,
                   admission_age decimal(5,2), first_icu_stay boolean, first_hosp_stay boolean, icu_intime timestamp)""")
    con.execute("""insert into mimiciv_derived.icustay_detail values
        (1, 101, 1001, 'M', 61, true, true, '2150-01-01 10:00'),
        (2, 102, 1002, 'F', 70, true, true, '2150-01-01 10:00'),
        (3, 103, 1003, 'M', 17, true, true, '2150-01-01 10:00'),
        (4, 104, 1004, 'F', 55, false, true, '2150-01-01 10:00')""")
    con.execute("""create table mimiciv_derived.chemistry (subject_id int, hadm_id int, charttime timestamp, specimen_id int,
                   albumin decimal(4,1), bicarbonate decimal(4,1), bun decimal(5,1), calcium decimal(4,1), chloride decimal(5,1),
                   creatinine decimal(5,2), glucose decimal(6,1), sodium decimal(5,1), potassium decimal(4,1))""")
    con.execute("""insert into mimiciv_derived.chemistry values
        (1, 101, '2150-01-01 06:00', 1, null, null, null, null, null, 2.0, null, null, null),
        (1, 101, '2150-01-01 07:00', 2, 3.0, 18, 20, 9.0, 104, 1.2, 300, 140, 4.0),
        (1, 101, '2150-01-02 07:00', 3, 3.5, 22, 18, 9.1, 101, 1.0, 120, 138, 4.1),
        (2, 102, '2150-01-01 07:00', 4, 2.5, 24, 30, 8.5, 100, 0.6, 90, 134, 3.9),
        (3, 103, '2150-01-01 07:00', 5, 4.0, 20, 10, 9.5, 100, 0.8, 100, 140, 4.0),
        (4, 104, '2150-01-01 07:00', 6, 4.0, 20, 10, 9.5, 100, 0.8, 100, 140, 4.0)""")
    con.execute("""create table mimiciv_derived.enzyme (subject_id int, hadm_id int, charttime timestamp, specimen_id int,
                   alt double, alp double, ast double, bilirubin_total double)""")
    con.execute("""insert into mimiciv_derived.enzyme values (1, 101, '2150-01-01 07:00', 7, 64, 90, 80, 1.0),
                   (1, 101, '2150-01-02 07:00', 8, 30, 90, 30, 1.0), (2, 102, '2150-01-01 07:00', 9, null, 90, 40, 1.0)""")
    con.execute("""create table mimiciv_derived.complete_blood_count (subject_id int, hadm_id int, charttime timestamp, specimen_id int,
                   hemoglobin double, platelet double, wbc double)""")
    con.execute("""insert into mimiciv_derived.complete_blood_count values (1, 101, '2150-01-01 07:00', 10, 12.0, 150, 8.0),
                   (2, 102, '2150-01-01 07:00', 11, 11.0, 210, 7.0)""")
    con.execute("create table mimiciv_derived.first_day_height (subject_id int, stay_id int, height double)")
    con.execute("insert into mimiciv_derived.first_day_height values (1, 1001, 175.0), (2, 1002, 160.0)")
    con.execute("""create table mimiciv_derived.first_day_weight (subject_id int, stay_id int, weight_admit double, weight double,
                   weight_min double, weight_max double)""")
    con.execute("insert into mimiciv_derived.first_day_weight values (1, 1001, 80.0, 80, 80, 80), (2, 1002, 64.0, 64, 64, 64)")
    con.execute("create table mimiciv_hosp.d_labitems (itemid int, label varchar, fluid varchar, category varchar)")
    con.execute("""insert into mimiciv_hosp.d_labitems values (50907, 'Cholesterol, Total', 'Blood', 'Chemistry'),
        (50904, 'Cholesterol, HDL', 'Blood', 'Chemistry'), (51000, 'Triglycerides', 'Blood', 'Chemistry'),
        (50905, 'Cholesterol, LDL, Calculated', 'Blood', 'Chemistry'), (51001, 'Triglycerides', 'Ascites', 'Chemistry')""")
    con.execute("""create table mimiciv_hosp.labevents (labevent_id int, subject_id int, hadm_id int, specimen_id int, itemid int,
                   charttime timestamp, valuenum double)""")
    con.execute("""insert into mimiciv_hosp.labevents values
        (1, 1, 101, 20, 50907, '2150-01-03 05:00', 200), (2, 1, 101, 20, 50904, '2150-01-03 05:00', 50),
        (3, 1, 101, 20, 51000, '2150-01-03 05:00', 150), (4, 1, 101, 20, 50905, '2150-01-03 05:00', 120),
        (5, 1, 101, 21, 51001, '2150-01-03 05:00', 999),
        (6, 2, 102, 22, 50907, '2150-01-03 05:00', 200), (7, 2, 102, 22, 50904, '2150-01-03 05:00', 50),
        (8, 2, 102, 22, 51000, '2150-01-03 05:00', 150), (9, 2, 102, 22, 50905, '2150-01-03 05:00', 100)""")
    return con


def test_extract_on_a_synthetic_duckdb_returns_the_right_variables_and_gold(tmp_path):
    con = make_db()
    out = tmp_path / "candidates.jsonl"
    counts = m.extract_from(con, out)
    rows = [json.loads(l) for l in out.open()]
    by = {(r["calculator"], r["hadm_id"]): r for r in rows}
    assert {h for _, h in by} <= {101, 102}  # minors and non-first stays never appear
    # CKD-EPI takes the first non-null creatinine (2.0 at 06:00); the anion-gap family the first complete panel
    ck = by[("CKD-EPI Equations for Glomerular Filtration Rate", 101)]
    assert ck["variables"] == {"sex": "Male", "age": [61, "years"], "creatinine": [2.0, "mg/dL"]}
    assert ck["gold"] == pytest.approx(m.ckd_epi_2021(2.0, 61, False), abs=1e-4)
    assert by[("Delta Gap", 101)]["gold"] == 6.0
    assert by[("Delta Ratio", 101)]["gold"] == pytest.approx(1.0)
    assert by[("Albumin Corrected Delta Gap", 101)]["gold"] == 8.5
    assert by[("Albumin Corrected Delta Ratio", 101)]["gold"] == pytest.approx(8.5 / 6, abs=1e-3)
    assert ("Delta Ratio", 102) not in by and ("Albumin Corrected Delta Ratio", 102) not in by  # HCO3 24
    assert counts["Delta Ratio"] == {"stays": 2, "candidates": 1, "agree_with_concept": 1}
    assert by[("Sodium Correction for Hyperglycemia", 101)]["gold"] == pytest.approx(144.8)
    fib = by[("Fibrosis-4 (FIB-4) Index for Liver Fibrosis", 101)]
    assert fib["variables"]["Platelet count"] == [150000, "µL"] and fib["gold"] == pytest.approx(61 * 80 / (150 * 8), abs=1e-3)
    assert ("Fibrosis-4 (FIB-4) Index for Liver Fibrosis", 102) not in by  # ALT missing
    assert by[("Body Surface Area Calculator", 101)]["gold"] == pytest.approx(math.sqrt(175 * 80 / 3600), abs=1e-3)
    assert by[("Ideal Body Weight", 102)]["gold"] == pytest.approx(45.5 + 2.3 * (160 / 2.54 - 60), abs=1e-4)
    assert by[("Adjusted Body Weight", 101)]["gold"] == pytest.approx(m.adjusted_body_weight(80, 175, False), abs=1e-4)
    fwd = by[("Free Water Deficit", 102)]
    assert fwd["variables"]["sex"] == "Female" and fwd["gold"] == pytest.approx(0.45 * 64 * (134 / 140 - 1), abs=0.01)
    # CrCl, male, BMI 26.1 -> adjusted body weight, first creatinine of the admission (2.0)
    cr = by[("Creatinine Clearance (Cockcroft-Gault Equation)", 101)]
    abw = m.adjusted_body_weight(80, 175, False)
    assert cr["gold"] == pytest.approx((140 - 61) * abw / (72 * 2.0), rel=1e-3)
    ldl = by[("LDL Calculated", 101)]
    assert ldl["gold"] == 120.0 and ldl["concept"] == 120.0
    assert ("LDL Calculated", 102) not in by and counts["LDL Calculated"]["agree_with_concept"] == 1  # lab says 100
    assert counts["_lipid_itemids"] == [[50904, "Cholesterol, HDL", "Blood"], [50905, "Cholesterol, LDL, Calculated", "Blood"],
                                        [50907, "Cholesterol, Total", "Blood"], [51000, "Triglycerides", "Blood"]]


def test_extract_records_a_missing_hosp_schema_and_continues(tmp_path):
    con = make_db()
    con.execute("drop table mimiciv_hosp.labevents")
    counts = m.extract_from(con, tmp_path / "c.jsonl")
    assert "error" in counts["LDL Calculated"] and counts["Delta Gap"]["candidates"] == 2


# ---------------------------------------------------------------- note filter and build

NOTE = ("Name: ___ Unit No: ___\nSex: F\nService: MEDICINE\nHPI: ___ is a 70 year old woman.\n"
        "Admission labs: Na-134 Cl-100 HCO3-24 Glucose-90 Creat-0.6 ALT-64 AST-80 Plt-150\n"
        "Height: 160 cm Weight: 64 kg\nBrief Hospital Course: long")


def test_note_support_checks_every_number_but_not_sex():
    fwd = {"age": [70, "years"], "weight": [64.0, "kg"], "sex": "Male", "Sodium": [134.0, "mEq/L"]}
    assert v1.note_supports(fwd, NOTE)  # sex string is not checked (note says F)
    assert not v1.note_supports({**fwd, "age": [71, "years"]}, NOTE)
    fib = {"age": [70, "years"], "Alanine aminotransferase": [64.0, "U/L"], "Aspartate aminotransferase": [80.0, "U/L"],
           "Platelet count": [150000, "µL"]}
    assert v1.note_supports(fib, NOTE)
    assert not v1.note_supports({**fib, "Platelet count": [151000, "µL"]}, NOTE)
    assert m.sex_header(NOTE) == "F" and m.sex_header("no header") is None


def cand(calc, hadm, gender="F", **kw):
    v = {"Sodium": [134.0, "mEq/L"], "Chloride": [100.0, "mEq/L"], "Bicarbonate": [24.0, "mEq/L"]}
    if calc == "Ideal Body Weight":
        v = {"sex": "Female" if gender == "F" else "Male", "height": [160.0, "cm"]}
    return dict(calculator=calc, subject_id=hadm, hadm_id=hadm, stay_id=hadm + 1000, gender=gender, variables=v,
                gold=round(m.gold_from_entities(calc, v), 5), concept=None, agrees=True, **kw)


def test_build_samples_formats_and_counts_overlap(tmp_path):
    cands = [cand("Delta Gap", h) for h in range(1, 6)] + [cand("Ideal Body Weight", h, gender="M" if h == 3 else "F") for h in range(1, 6)]
    cands.append(cand("Delta Gap", 99))
    notes = {h: NOTE for h in range(1, 6)}
    notes[99] = NOTE.replace("Na-134", "Na-135")
    v1_hadm = {1: "Anion Gap", 2: "Serum Osmolality"}
    cases, report = m.build(cands, notes, per_calculator=2, seed=3, max_note_words=0, v1_hadm=v1_hadm)
    assert report["per_calculator"]["Delta Gap"] == {"supported": 5, "kept": 2}
    assert report["per_calculator"]["Ideal Body Weight"]["kept"] == 2
    assert report["dropped"] == {"value not in note": 1}
    assert len({c["Note ID"].split("-")[1] for c in cases}) == 4  # an admission is used once within v2
    for i, c in enumerate(cases):
        assert c["Note ID"].startswith("mimicv2-") and c["Row Number"] == str(i)
        assert c["Question"] == m.QUESTIONS[c["Calculator Name"]] and c["Note Type"] == m.NOTE_TYPE
        assert c["Output Type"] == "decimal" and ast.literal_eval(c["Relevant Entities"])
        lo, hi, gt = float(c["Lower Limit"]), float(c["Upper Limit"]), float(c["Ground Truth Answer"])
        assert lo <= gt <= hi and hi - lo == pytest.approx(0.1 * abs(gt), abs=1e-4)
    dg = [c for c in cases if c["Calculator Name"] == "Delta Gap"][0]
    assert float(dg["Ground Truth Answer"]) == -2.0 and float(dg["Lower Limit"]) == -2.1  # negative gold band
    ov = report["overlap_with_v1"]
    kept_hadm = {int(c["Note ID"].split("-")[1]) for c in cases}
    assert ov["v1_cases"] == 2 and ov["v2_cases_sharing_admission"] == len(kept_hadm & {1, 2})
    assert ov["same_calculator_name"] == 0
    audit = report["sex_header_audit"]
    assert sum(audit.values()) == 2 and audit["absent"] == 0  # only Ideal Body Weight has a sex input here
    _, report2 = m.build(cands, notes, per_calculator=2, seed=3, max_note_words=0, v1_hadm=None)
    assert report2["overlap_with_v1"] is None
    cases3, _ = m.build(cands, notes, per_calculator=2, seed=3, max_note_words=0, v1_hadm=v1_hadm)
    assert cases3 == cases  # fixed seed


def test_v1_admissions_reads_v1_note_ids(tmp_path):
    p = tmp_path / "test.jsonl"
    p.write_text("\n".join(json.dumps({"Note ID": nid, "Calculator Name": "Anion Gap"})
                           for nid in ["mimic-123-0", "mimic-456-1", "mimicv2-789-0"]) + "\n")
    assert m.v1_admissions(str(p)) == {123: "Anion Gap", 456: "Anion Gap"}
    assert m.v1_admissions(str(tmp_path / "missing.jsonl")) is None


# ---------------------------------------------------------------- MedCalc-Bench gold-reproduction gate

def load_test_split():
    if TEST_SPLIT_CSV.exists():
        with TEST_SPLIT_CSV.open(newline="") as fh:
            return list(csv.DictReader(fh))
    try:
        from prepare_hf_medcalc_bench import DEFAULT_DATASET_ID, DEFAULT_DATASET_REVISION, convert_rows, load_hf_rows
        return convert_rows(load_hf_rows(DEFAULT_DATASET_ID, "test", revision=DEFAULT_DATASET_REVISION))
    except Exception as exc:  # offline, or no `datasets` package
        pytest.skip(f"MedCalc-Bench test split unavailable ({type(exc).__name__}); "
                    f"run prepare_hf_medcalc_bench.py to cache {TEST_SPLIT_CSV.relative_to(ROOT)}")


@pytest.fixture(scope="module")
def test_split():
    return load_test_split()


@pytest.mark.parametrize("calc", V2)
def test_rule_reproduces_every_medcalc_bench_test_row(test_split, calc):
    rows = [r for r in test_split if r["calculator_name"] == calc]
    assert len(rows) == 20, (calc, len(rows))
    misses = []
    for r in rows:
        gold = m.gold_from_entities(calc, ast.literal_eval(r["relevant_entities"]))
        lo, hi = sorted((float(r["lower_limit"]), float(r["upper_limit"])))
        if not lo - 1e-9 <= gold <= hi + 1e-9:
            misses.append((r["id"], gold, r["ground_truth_answer"]))
    assert not misses, misses


LIBRARY_COVERED = [c for c in V2 if m.lib.has_tool_calculator(c)]


def test_the_library_covers_eight_v2_calculators():
    assert len(LIBRARY_COVERED) == 8 and "CKD-EPI Equations for Glomerular Filtration Rate" not in LIBRARY_COVERED


@pytest.mark.parametrize("calc", LIBRARY_COVERED)
def test_library_also_reproduces_every_medcalc_bench_test_row(test_split, calc):
    rows = [r for r in test_split if r["calculator_name"] == calc]
    misses = []
    for r in rows:
        ans = m.library_answer(calc, ast.literal_eval(r["relevant_entities"]))
        lo, hi = sorted((float(r["lower_limit"]), float(r["upper_limit"])))
        if not lo - 1e-9 <= ans <= hi + 1e-9:
            misses.append((r["id"], ans, r["ground_truth_answer"]))
    assert rows and not misses, misses


def test_candidate_is_dropped_when_the_library_disagrees(monkeypatch):
    row = dict(subject_id=1, hadm_id=2, stay_id=3, gender="M", age=50, sodium=141.0, weight=70.0)
    c = m.candidate("Free Water Deficit", row)
    assert c["gold"] == pytest.approx(0.6 * 70 * (141 / 140 - 1), abs=1e-5) and c["library"] == pytest.approx(c["gold"], abs=0.0051)
    monkeypatch.setattr(m, "library_answer", lambda calc, e: 99.0)
    assert m.candidate("Free Water Deficit", row) is None
