"""Tidy tables and agreement for the returned manual reviews (#151, #167/#247, #176, correct-but-crossing).

    python analysis/clinician_reviews.py            (from gpt_and_med_lm_evaluation/)

Inputs, all committed unchanged under `annotation/returned/` (see its README):
  BODHI_manual_review_Feras.xlsx         Feras Fayez: #151 extra reader (9 rows), #176 audit (30), #167 rater 2 (27)
  band_crossing_merged_Kaan_Feras.xlsx   correct-but-crossing: Angelo (reader A), Urvik (reader B), merged by Kaan,
                                         X1 adjudicated by Feras
  band_crossing_key.csv                  model and arm behind each blinded item (never shown to the readers)
and the per-family verdicts `analysis/reference_band_clinician_review*.csv` (Angelo, Tjasa, Feras).

Outputs (nothing in the primary analysis is read or changed):
  output/experiments/error_severity/reference_band_rater2_feras.csv      Feras's 27 cut-point rows as filled
  output/experiments/error_severity/reference_band_rater_verdicts.csv    family x reviewer verdicts and majority
  output/experiments/error_severity/reference_band_rater_agreement.csv   pairwise agreement, Cohen and Fleiss kappa
  output/experiments/error_severity/correct_band_crossing_adjudicated.csv
  output/experiments/failure_audit/extra_reader_feras.csv
  output/experiments/riskcalcs_audit/riskcalcs_audit_feras.csv, riskcalcs_audit_feras_summary.csv
"""
from __future__ import annotations

import itertools
from collections import Counter
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

EVAL_DIR = Path(__file__).resolve().parents[1]
RETURNED = EVAL_DIR / "annotation" / "returned"
OUT = EVAL_DIR / "output" / "experiments"
FERAS_XLSX = RETURNED / "BODHI_manual_review_Feras.xlsx"
CROSSING_XLSX = RETURNED / "band_crossing_merged_Kaan_Feras.xlsx"
CROSSING_KEY = RETURNED / "band_crossing_key.csv"
REVIEWS = {
    "Angelo": EVAL_DIR / "analysis" / "reference_band_clinician_review.csv",
    "Tjasa": EVAL_DIR / "analysis" / "reference_band_clinician_review_tjasa.csv",
    "Feras": EVAL_DIR / "analysis" / "reference_band_clinician_review_feras.csv",
}
FIRST_READER_KEY = EVAL_DIR / "annotation" / "failure_audit_second_reader" / "first_reader_key.csv"
ANNOTATIONS = EVAL_DIR / "analysis" / "failure_audit_annotations.csv"
RISKCALCS_SAMPLE = EVAL_DIR / "annotation" / "riskcalcs_audit" / "sample_30.csv"
VERDICTS = {"keep", "change"}


def sheet(path: Path, name: str) -> pd.DataFrame:
    """One tab as a frame: first row is the header, rows without an item code are dropped."""
    ws = load_workbook(path, read_only=True, data_only=True)[name]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h).strip() if h is not None else f"col{i}" for i, h in enumerate(rows[0])]
    frame = pd.DataFrame([list(r) for r in rows[1:]], columns=header)
    frame = frame[frame.iloc[:, 0].notna()].reset_index(drop=True)
    return frame.map(lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(v).strip())


# ---------------------------------------------------------------- agreement statistics
def cohen_kappa(a: list[str], b: list[str]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two equal, non-empty lists")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n ** 2
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(ratings: list[list[str]]) -> float:
    """ratings: one list per item, one label per rater (same number of raters per item)."""
    m = len(ratings[0])
    if any(len(r) != m for r in ratings) or m < 2:
        raise ValueError("Fleiss kappa needs the same number (>=2) of raters per item")
    labels = sorted({x for r in ratings for x in r})
    n = len(ratings)
    counts = [[r.count(k) for k in labels] for r in ratings]
    p_items = [(sum(c * c for c in row) - m) / (m * (m - 1)) for row in counts]
    p_bar = sum(p_items) / n
    p_j = [sum(row[j] for row in counts) / (n * m) for j in range(len(labels))]
    pe = sum(p * p for p in p_j)
    return float("nan") if pe == 1 else (p_bar - pe) / (1 - pe)


# ---------------------------------------------------------------- #167 / #247 reference bands
def rater2_feras() -> pd.DataFrame:
    frame = sheet(FERAS_XLSX, "167 Items rater 2")
    if len(frame) != 27 or (frame["Independent source agrees *"] == "").any():
        raise ValueError("Feras's 167 tab should have 27 answered rows")
    frame.insert(0, "rater", "Feras Fayez (rater 2)")
    return frame


def family_verdicts() -> pd.DataFrame:
    """One row per family, one column per reviewer ('' = left blank), plus the majority of those answered."""
    per = {}
    for who, path in REVIEWS.items():
        review = pd.read_csv(path, dtype=str, keep_default_na=False)
        bad = review[~review.clinician_verdict.isin(VERDICTS | {""})]
        if not bad.empty:
            raise ValueError(f"{who}: bad verdicts {list(bad.calculator_name)}")
        fam = review.groupby("family", sort=False).clinician_verdict.agg(set)
        if (fam.map(len) != 1).any():
            raise ValueError(f"{who}: one family has mixed verdicts")
        per[who] = fam.map(lambda s: next(iter(s)))
    table = pd.DataFrame(per)
    if table.isna().any().any():
        raise ValueError("reviewers cover different families")

    def majority(row):
        c = Counter(v for v in row if v)
        top = c.most_common()
        if not top:
            return ""
        return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else "tie"

    table["answered"] = table.apply(lambda r: sum(bool(v) for v in r), axis=1)
    table["majority"] = table[list(REVIEWS)].apply(majority, axis=1)
    table["unanimous"] = table[list(REVIEWS)].apply(lambda r: len({v for v in r if v}) == 1 and all(r), axis=1)
    return table.rename_axis("family").reset_index()


def agreement(verdicts: pd.DataFrame) -> pd.DataFrame:
    out = []
    for a, b in itertools.combinations(REVIEWS, 2):
        both = verdicts[(verdicts[a] != "") & (verdicts[b] != "")]
        agree = int((both[a] == both[b]).sum())
        out.append(dict(comparison=f"{a} vs {b}", families=len(both), agree=agree,
                        pct_agreement=round(100 * agree / len(both), 1),
                        kappa=round(cohen_kappa(list(both[a]), list(both[b])), 3), statistic="Cohen"))
    full = verdicts[verdicts.answered == len(REVIEWS)]
    unanimous = int(full.unanimous.sum())
    out.append(dict(comparison="all three", families=len(full), agree=unanimous,
                    pct_agreement=round(100 * unanimous / len(full), 1),
                    kappa=round(fleiss_kappa(full[list(REVIEWS)].values.tolist()), 3), statistic="Fleiss"))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- correct-but-crossing
def crossing_adjudicated() -> tuple[pd.DataFrame, dict]:
    merged = sheet(CROSSING_XLSX, "Merged")
    key = pd.read_csv(CROSSING_KEY, dtype=str, keep_default_na=False)
    if list(merged.Item) != list(key.item):
        raise ValueError("merged sheet and key list different items")
    ws = load_workbook(CROSSING_XLSX, read_only=True, data_only=True)["Feras review"]
    feras = [" ".join(str(v) for v in r if v is not None) for r in ws.iter_rows(values_only=True)]
    feras_text = " / ".join(x for x in feras if x.strip())
    frame = merged.merge(key[["item", "families", "arms", "case_seed_rows"]], left_on="Item", right_on="item")
    frame = frame.drop(columns="item")
    frame["adjudicated_by"] = frame.apply(lambda r: "Feras Fayez" if r.Agreement == "disagree" else "", axis=1)
    frame["adjudication"] = frame.apply(lambda r: feras_text if r.adjudicated_by else "", axis=1)
    a, b = list(frame.Angelo), list(frame.Urvik)
    rows = frame.case_seed_rows.astype(int)
    final_yes = frame.Final == "yes"
    summary = dict(items=len(frame), case_seed_rows=int(rows.sum()),
                   readers_agree=int(sum(x == y for x, y in zip(a, b))),
                   kappa=round(cohen_kappa(a, b), 3),
                   final_changes_items=int(final_yes.sum()),
                   final_changes_case_seed_rows=int(rows[final_yes].sum()),
                   arms=";".join(sorted(set(frame.arms))))
    return frame, summary


# ---------------------------------------------------------------- #151 failure audit, extra reader
def failure_extra_reader() -> pd.DataFrame:
    feras = sheet(FERAS_XLSX, "151 Items")[["#", "Calculator", "Code *", "Flag", "Notes"]]
    feras.columns = ["item", "calculator", "feras_code", "feras_flag", "feras_notes"]
    key = pd.read_csv(FIRST_READER_KEY, dtype=str, keep_default_na=False)
    ann = pd.read_csv(ANNOTATIONS, dtype=str, keep_default_na=False)
    frame = feras.merge(key[["item", "family", "id", "seed", "case_key", "first_reader_category"]], on="item")
    frame = frame.merge(ann[["family", "id", "seed", "category", "formula_underspecified"]],
                        on=["family", "id", "seed"], how="left")
    if len(frame) != 9 or frame.category.isna().any():
        raise ValueError("151: every item must match one committed annotation")
    frame = frame.rename(columns={"category": "final_category", "formula_underspecified": "final_convention_flag"})
    frame["category_agrees_final"] = frame.feras_code == frame.final_category
    frame["underspecified_agrees_final"] = (frame.feras_flag == "formula underspecified") == (
        frame.final_convention_flag == "True")
    return frame


# ---------------------------------------------------------------- #176 RiskCalcs audit
def riskcalcs_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = sheet(FERAS_XLSX, "176 Items")
    if len(frame) != 30 or (frame["Concern type *"] == "").any():
        raise ValueError("176: 30 answered rows expected")
    sample = pd.read_csv(RISKCALCS_SAMPLE, dtype=str)
    if list(sample["item"]) != list(frame["#"]) or list(sample.riskcalc_id) != list(frame["PubMed ID"]):
        raise ValueError("176: rows differ from the committed sample_30.csv")
    keep = ["#", "PubMed ID", "Calculator", "Specialty", "Intended use", "Concern type *",
            frame.columns[10], "Source *", "Reproduces the example *", "Your result for the example",
            "Concern (one or two sentences)", "Notes"]
    frame = frame[keep]
    frame.columns = ["item", "pmid", "calculator", "specialty", "intended_use", "concern_type", "guideline",
                     "source", "reproduces_example", "auditor_result", "concern", "notes"]
    summary = pd.concat([
        frame.concern_type.value_counts().rename_axis("value").reset_index().assign(field="concern_type"),
        frame.reproduces_example.value_counts().rename_axis("value").reset_index().assign(field="reproduces_example"),
    ])[["field", "value", "count"]]
    return frame, summary


def main() -> None:
    (OUT / "error_severity").mkdir(parents=True, exist_ok=True)
    (OUT / "failure_audit").mkdir(parents=True, exist_ok=True)
    (OUT / "riskcalcs_audit").mkdir(parents=True, exist_ok=True)

    rater2_feras().to_csv(OUT / "error_severity" / "reference_band_rater2_feras.csv", index=False)
    verdicts = family_verdicts()
    verdicts.to_csv(OUT / "error_severity" / "reference_band_rater_verdicts.csv", index=False)
    agree = agreement(verdicts)
    agree.to_csv(OUT / "error_severity" / "reference_band_rater_agreement.csv", index=False)
    print(verdicts.to_string(index=False), "\n")
    print(agree.to_string(index=False), "\n")

    crossing, summary = crossing_adjudicated()
    crossing.to_csv(OUT / "error_severity" / "correct_band_crossing_adjudicated.csv", index=False)
    print(crossing[["Item", "Calculator", "Gold (ms)", "Answer (ms)", "Angelo", "Urvik", "Final",
                    "families", "arms", "case_seed_rows"]].to_string(index=False))
    print(summary, "\n")

    extra = failure_extra_reader()
    extra.to_csv(OUT / "failure_audit" / "extra_reader_feras.csv", index=False)
    print(extra[["item", "calculator", "feras_code", "feras_flag", "final_category", "final_convention_flag"]]
          .to_string(index=False), "\n")

    audit, audit_summary = riskcalcs_audit()
    audit.to_csv(OUT / "riskcalcs_audit" / "riskcalcs_audit_feras.csv", index=False)
    audit_summary.to_csv(OUT / "riskcalcs_audit" / "riskcalcs_audit_feras_summary.csv", index=False)
    print(audit_summary.to_string(index=False))


if __name__ == "__main__":
    main()
