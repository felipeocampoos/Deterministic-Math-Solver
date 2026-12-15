"""Every benchmark calculator that has a formula must get its own formula, not a neighbour's.

Regression test for the alias defect found 2026-09-05: Delta Gap, Delta Ratio and the two
albumin-corrected delta calculators were aliased onto the plain Anion Gap text, so every
open-book arm computed a plain anion gap for them and scored near zero.
"""
import csv
from pathlib import Path

import calculator_formulas as cf


def test_delta_calculators_have_their_own_formula():
    assert "12" in cf.get_formula("Delta Gap")
    assert "24" in cf.get_formula("Delta Ratio") and "12" in cf.get_formula("Delta Ratio")
    assert "albumin" in cf.get_formula("Albumin Corrected Delta Gap").lower()
    assert "24" in cf.get_formula("Albumin Corrected Delta Ratio")
    assert "albumin" in cf.get_formula("Albumin Corrected Anion Gap").lower()
    assert "2.8" in cf.get_formula("Serum Osmolality") and "18" in cf.get_formula("Serum Osmolality")


def test_delta_calculators_do_not_share_the_anion_gap_text():
    plain = cf.get_formula("Anion Gap")
    for n in [
        "Delta Gap",
        "Delta Ratio",
        "Albumin Corrected Delta Gap",
        "Albumin Corrected Delta Ratio",
        "Albumin Corrected Anion Gap",
    ]:
        assert cf.get_formula(n) != plain, f"{n} still receives the plain Anion Gap text"
    assert "albumin" not in plain.lower(), "plain Anion Gap text still mentions the albumin correction (#149)"


def test_serum_osmolality_does_not_share_the_osmolal_gap_text():
    osmolal_gap = cf.get_formula("Osmolal Gap")
    serum_osm = cf.get_formula("Serum Osmolality")
    assert serum_osm != osmolal_gap, "Serum Osmolality still receives the Osmolal Gap text (#149)"
    assert "gap" not in serum_osm.lower(), "Serum Osmolality text still frames a measured-minus-calculated gap"


def test_aliases_only_rename_never_redirect():
    """Every remaining alias must map a benchmark name onto the same calculator under another
    spelling, never onto a different quantity (the #149 re-audit found the previous two
    cross-calculator exceptions -- Albumin Corrected Anion Gap and Serum Osmolality -- both
    producing wrong answers, so those two now have their own formula text instead)."""
    for alias, canonical in cf.FORMULA_ALIASES.items():
        a = cf.normalize_calculator_name(alias).split()
        c = cf.normalize_calculator_name(canonical).split()
        assert set(a) & set(c), f"{alias!r} -> {canonical!r} share no word"
    assert "2.5" in cf.get_formula("Albumin Corrected Anion Gap")
    assert "2.8" in cf.get_formula("Serum Osmolality") and "18" in cf.get_formula("Serum Osmolality")


# ---------------------------------------------------------------------------
# Completeness audit of the 55 supplied formula texts against the benchmark's
# worked solutions (analysis/formula_catalogue_audit.csv, 2026-09-06). Each
# entry below is a constant, branch or convention the benchmark applies in its
# own explanations and the supplied text did not carry before the audit.
# ---------------------------------------------------------------------------
AUDIT_CSV = Path(__file__).resolve().parents[1] / "analysis" / "formula_catalogue_audit.csv"

REPAIRED_KEYWORDS = {
    "Albumin Corrected Anion Gap": ["2.5", "albumin"],
    "Serum Osmolality": ["2.8", "18"],
    "Adjusted Body Weight": ["45.5", "2.3", "0.4"],
    "APACHE II Score": ["15 \u2212 GCS", "A-a gradient", "\u226575 = +6", "+8"],
    "Body Surface Area Calculator": ["3600", "Mosteller"],
    "Caprini Score for Venous Thromboembolism (2005)": ["arthroplasty +5", "plaster cast +2", "20210A"],
    "Charlson Comorbidity Index (CCI)": ["50\u201359 = +1", "\u226580 = +4", "AIDS"],
    "Creatinine Clearance (Cockcroft-Gault Equation)": ["18.5", "0.85", "smaller of ideal body weight"],
    "Estimated Due Date": ["cycle length \u2212 28", "40 weeks"],
    "Framingham Risk Score for Hard Coronary Heart Disease": ["52.00961", "31.764001", "0.9402", "0.98767"],
    "Free Water Deficit": ["0.45", "18\u201364", "child"],
    "Glasgow Coma Score (GCS)": ["not testable", "full score"],
    "Glasgow-Blatchford Bleeding Score (GBS)": ["18.2", "22.4", "\u2265110"],
    "HAS-BLED Score for Major Bleeding Risk": ["2.26", "\u22658 drinks", "60%"],
    "HEART Score for Major Cardiac Events": ["highly suspicious +2", "1\u20133", "ST deviation +2"],
    "Maintenance Fluids Calculations": ["4 mL/kg/hr", "40 mL/hr", "60 mL/hr"],
    "MELD Na (UNOS/OPTN)": ["0.957", "0.378", "1.120", "0.643", "125", "40"],
    "Morphine Milligram Equivalents (MME) Calculator": ["4.7", "0.15", "buprenorphine 10"],
    "PERC Rule for Pulmonary Embolism": ["count", "\u226550", "0\u20138"],
    "PSI Score: Pneumonia Severity Index for CAP": ["+30 neoplastic", "+20 liver", "hematocrit"],
    "QTc Bazett Calculator": ["60 / heart rate"],
    "QTc Framingham Calculator": ["60 / heart rate", "154"],
    "QTc Fridericia Calculator": ["60 / heart rate", "1/3"],
    "QTc Rautaharju Calculator": ["120 + heart rate", "180"],
    "Sequential Organ Failure Assessment (SOFA) Score": ["\u2265400", "dobutamine", "500 mL/day"],
    "Sodium Correction for Hyperglycemia": ["0.024"],
    "Steroid Conversion Calculator": ["cortisone 25", "prednisolone 5", "triamcinolone 4"],
    "Target weight": ["target BMI", "height(m)\u00b2"],
}


def test_every_repaired_text_carries_its_constant_or_branch():
    """The audit's repairs are locked: each text keeps the constant or branch it was missing."""
    for name, keywords in REPAIRED_KEYWORDS.items():
        text = cf.get_formula(name)
        assert text, f"{name!r} has no formula text"
        for kw in keywords:
            assert kw in text, f"{name!r} lost {kw!r} from its formula text"


def test_audit_file_covers_the_benchmark_and_reports_every_row_complete():
    rows = list(csv.DictReader(AUDIT_CSV.open(encoding="utf-8")))
    assert len(rows) == 55
    assert {r["status_after"] for r in rows} == {"complete"}
    assert {r["status_before"] for r in rows} <= {"complete", "incomplete", "wrong"}
    repaired = {r["calculator"] for r in rows if r["status_before"] != "complete"}
    assert repaired == set(REPAIRED_KEYWORDS)
    for r in rows:
        assert cf.get_formula(r["calculator"]), f"{r['calculator']!r} has no formula text"
        if r["status_before"] == "complete":
            assert r["missing_or_wrong"] == "none" and r["change_made"] == "none"
        else:
            assert r["missing_or_wrong"] != "none" and r["change_made"] != "none"


def test_library_covers_the_benchmark_name_for_serum_osmolality():
    """The hand-written library is keyed by benchmark calculator name. Serum Osmolality used to
    resolve only through a formula alias, so removing the alias silently cut coverage from 440 to
    420 cases (found 2026-09-07)."""
    from tool_calculators import has_tool_calculator
    assert has_tool_calculator("Serum Osmolality")
