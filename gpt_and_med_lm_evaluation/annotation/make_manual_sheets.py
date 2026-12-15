"""Build the Excel workbooks for the manual (no-AI) tasks, in the layout of Sebastian's review sheets.

Three tasks, one workbook each (the synthetic-note hand check, #185, already has handcheck_A..D.xlsx):

  second_reader   #151  second reader of the failure audit            9 rows, blind to the first reader
  riskcalcs_audit #176  literature audit of RiskCalcs calculators     30 calculators, stratified sample
  reference_bands #167  independent clinical bands for error severity 27 cut-points (17 calculators)

Every workbook has a "Read me first" tab (what to do, what each code means, what is NOT being judged),
an "Items" tab with dropdown answers and a notes column, and, where a text is too long for a cell, a
"Long entries" tab keyed by the item number. Answer cells carry list validation, so a typo cannot enter.

Deterministic: fixed sample seed, no timestamps in the content. Run from gpt_and_med_lm_evaluation/:

  python annotation/make_manual_sheets.py [--out annotation] [--riskcalcs PATH] [--thresholds PATH]

--riskcalcs is the pinned RiskCalcs json (default: the cache next to the inventory outputs, else the
adapter downloads the pinned commit). --thresholds is the reference-band table (default
analysis/reference_band_thresholds.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

SAMPLE_SEED = 20261029
AUDIT_SAMPLE_SIZE = 30
CELL_LIMIT = 1500            # characters; longer texts go to the "Long entries" tab
EXCEL_LIMIT = 32000

HEADER_FILL = PatternFill("solid", fgColor="EDEFF2")
ANSWER_FILL = PatternFill("solid", fgColor="F6F8FA")
HEADER_FONT = Font(bold=True, color="1F2328")
THIN = Side(style="thin", color="D1D9E0")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
TOP_WRAP = Alignment(vertical="top", wrap_text=True)
_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean(value) -> str:
    text = _ILLEGAL.sub("", "" if value is None else str(value)).strip()
    if len(text) > EXCEL_LIMIT:
        raise ValueError(f"cell text of {len(text)} characters exceeds the workbook limit")
    return text


def new_sheet(wb: Workbook, name: str):
    """A new sheet; the default blank sheet of a fresh workbook is reused for the first one."""
    if len(wb.worksheets) == 1 and wb.active.title == "Sheet" and wb.active.max_row == 1 and wb.active["A1"].value is None:
        wb.active.title = name
        return wb.active
    return wb.create_sheet(name)


def read_me(wb: Workbook, title: str, lines: list[tuple[str, str]], name: str = "Read me first",
            subs: dict[str, str] | None = None) -> None:
    """lines: (style, text); style is 'p' paragraph, 'h' bold line, 'e' indented example, 'i' italic."""
    ws = new_sheet(wb, name)
    ws.column_dimensions["A"].width = 110
    ws["A1"] = title
    ws["A1"].font = Font(size=16, bold=True)
    row = 2
    for style, text in lines:
        for old, new in (subs or {}).items():
            text = text.replace(old, new)
        if style == "gap":
            row += 1
            continue
        cell = ws.cell(row=row, column=1, value=clean(text))
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        if style == "h":
            cell.font = Font(size=12, bold=True)
        elif style == "i":
            cell.font = Font(italic=True)
        elif style == "e":
            cell.value = "      " + clean(text)
        ws.row_dimensions[row].height = max(18, 16 * math.ceil(len(cell.value) / 125))
        row += 1


def estimate_height(values: list[tuple[str, float]]) -> float:
    lines = 1
    for text, width in values:
        per_line = max(8, int(width * 1.05))
        count = sum(max(1, math.ceil(len(part) / per_line)) for part in str(text).split("\n"))
        lines = max(lines, count)
    return min(409.0, max(30.0, 15.0 * lines))


def items_sheet(wb: Workbook, headers: list[str], widths: list[float], rows: list[list[str]],
                dropdowns: dict[int, tuple[list[str], str]], answer_cols: set[int],
                freeze: str = "B2", colors: dict[int, dict[str, str]] | None = None, name: str = "Items") -> None:
    """dropdowns: column index (0-based) -> (allowed values, prompt). answer_cols are shaded."""
    ws = new_sheet(wb, name)
    for c, (head, width) in enumerate(zip(headers, widths), start=1):
        cell = ws.cell(row=1, column=c, value=head)
        cell.fill, cell.font, cell.border = HEADER_FILL, HEADER_FONT, BORDER
        cell.alignment = Alignment(vertical="top", wrap_text=True)
        ws.column_dimensions[cell.column_letter].width = width
    ws.row_dimensions[1].height = 32
    for r, values in enumerate(rows, start=2):
        for c, value in enumerate(values, start=1):
            cell = ws.cell(row=r, column=c, value=clean(value))
            cell.alignment, cell.border = TOP_WRAP, BORDER
            if (c - 1) in answer_cols:
                cell.fill = ANSWER_FILL
        ws.row_dimensions[r].height = estimate_height(
            [(values[c], widths[c]) for c in range(len(values)) if c not in answer_cols])
    last = len(rows) + 1
    for col, (allowed, prompt) in dropdowns.items():
        letter = ws.cell(row=1, column=col + 1).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(allowed) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Code", error=prompt)
        ws.add_data_validation(dv)
        dv.add(f"{letter}2:{letter}{last}")
        for value, color in (colors or {}).get(col, {}).items():
            ws.conditional_formatting.add(
                f"{letter}2:{letter}{last}",
                CellIsRule(operator="equal", formula=[f'"{value}"'], font=Font(color=color)))
    ws.freeze_panes = freeze


def long_entries(wb: Workbook, head: str, entries: list[tuple[str, str]], name: str = "Long entries") -> None:
    ws = new_sheet(wb, name)
    ws.column_dimensions["A"].width = 7
    ws.column_dimensions["B"].width = 120
    for c, text in enumerate(["#", head], start=1):
        cell = ws.cell(row=1, column=c, value=text)
        cell.fill, cell.font, cell.border = HEADER_FILL, HEADER_FONT, BORDER
    row = 2
    for key, text in entries:
        for k, line in enumerate(clean(text).split("\n")):
            ws.cell(row=row, column=1, value=key if k == 0 else None).alignment = TOP_WRAP
            cell = ws.cell(row=row, column=2, value=line)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            row += 1
    ws.freeze_panes = "B2"


def pointer(text: str, key: str, long_name: str = "Long entries") -> str:
    return f"Long entry. Read it in full on the '{long_name}' tab under {key}, then answer on this tab." \
        if len(text) > CELL_LIMIT else text


# --------------------------------------------------------------------------------------------------
# 1. Second reader of the failure audit (#151)
# --------------------------------------------------------------------------------------------------
SECOND_CODES = ["incorrect formula translation", "wrong variables or units", "wrong branch", "none fits"]
SECOND_FLAGS = ["formula underspecified", "unsure"]


def tab_names(prefix: str) -> dict:
    """Sheet names for one task, and the wording that points a reader at them."""
    names = {"readme": f"{prefix}Read me first" if not prefix else f"{prefix}Read me",
             "items": f"{prefix}Items", "long": f"{prefix}Long entries", "cross": f"{prefix}Cross-check"}
    names["subs"] = {"the Items tab": f"the '{names['items']}' tab", "this tab": "this tab",
                     "'Long entries' tab": f"'{names['long']}' tab", "Items tab": f"'{names['items']}' tab"}
    return names


def gold_text(q: dict) -> str:
    """The gold answer, with the accepted range only when it is not a single value."""
    gold, low, high = q["ground_truth_answer"], q["lower_limit"], q["upper_limit"]
    return gold if low == high else f"{gold} (accepted {low} to {high})"


def build_second_reader(out: Path, who: str, wb: Workbook | None = None, prefix: str = "") -> dict:
    names = tab_names(prefix)
    queue = list(csv.DictReader(open(ROOT / "output/experiments/failure_audit/second_reader_queue.csv",
                                     encoding="utf-8")))
    rows, longs, key = [], [], []
    for i, q in enumerate(queue, start=1):
        number = f"R{i:02d}"
        program = clean(q["program"])
        longs_here = {"program": program, "formula": clean(q["supplied_formula"]),
                      "question": clean(q["question"]), "worked": clean(q["ground_truth_explanation"])}
        cells = {}
        for name, text in longs_here.items():
            if len(text) > CELL_LIMIT:
                longs.append((number, f"[{name}]\n{text}"))
                cells[name] = pointer(text, number, names["long"])
            else:
                cells[name] = text
        rows.append([number, q["calculator_name"], cells["question"], cells["formula"], cells["program"],
                     cells["worked"], q["parsed_prediction"], gold_text(q), "", "", ""])
        key.append({"item": number, "checkpoint": q["checkpoint"],
                    "family": q["family"], "id": q["id"], "seed": q["seed"], "calculator": q["calculator_name"],
                    "first_reader_category": q["proposed_category"], "first_reader_why_unsure": q["why_unsure"],
                    "case_key": f"{q['checkpoint']}|{q['id']}"})
    distinct = len({k["case_key"] for k in key})
    standalone = wb is None
    wb = wb or Workbook()
    read_me(wb, "Nine programs, one second reading", [
        ("p", f"Second reader for the failure audit (issue #151). One reader ({who}), about 30 to 45 minutes."),
        ("gap", ""),
        ("p", "Each row on the Items tab is one case where a language model wrote a short Python program to "
              "compute a clinical score from a patient note, and its answer missed the benchmark's gold answer. "
              "You see the question, the formula text the model was given, the program it wrote, the benchmark's own "
              "worked solution, the model's answer and the gold answer. You do not see which model it was, or what "
              "the first reader decided. That is on purpose: your reading must be independent, or the agreement "
              "between the two readers means nothing."),
        ("gap", ""),
        ("p", f"The Items tab has {len(rows)} rows but {distinct} distinct cases: some cases appear twice, because the "
              "same case was run under two seeds and the model wrote a program each time. Judge every row on its own "
              "program, as written; the two programs, and the two answers, can differ."),
        ("gap", ""),
        ("p", "Pick one code from the dropdown in column I (Code):"),
        ("p", "incorrect formula translation: the program does not implement the supplied formula."),
        ("e", 'Example: the formula multiplies by 0.85 for women and the program multiplies by 0.58.'),
        ("p", "wrong variables or units: the program implements the formula, but feeds it the wrong value or unit "
              "for this note."),
        ("e", 'Example: the note gives creatinine 88 umol/L and the program uses 88 as mg/dL.'),
        ("p", "wrong branch: the formula has cases or thresholds and the program takes the wrong one."),
        ("e", 'Example: three age bands, and the program applies the middle band to a 70-year-old.'),
        ("p", "none fits: the program looks right and the gold answer looks wrong, or the failure is something "
              "else. Say what in Notes."),
        ("gap", ""),
        ("p", "Column J (Flag) is optional. formula underspecified: the formula text does not say how to treat "
              "something the case needs, for example a finding the note never mentions, so more than one reading "
              "is reasonable. unsure: you are not confident in your code."),
        ("gap", ""),
        ("p", "Notes (column K) are required when the code is none fits or a flag is set; one sentence is enough."),
        ("p", "By hand, no AI tools, otherwise the check is circular. Read cold: no searching, no comparing with "
              "anyone, including the first reader. Save the file and send it back when done."),
        ("i", "You are judging why the program missed the gold answer, not whether the model is any good."),
    ], name=names["readme"], subs=names["subs"])
    items_sheet(
        wb,
        ["#", "Calculator", "Question", "Formula text the model was given", "Program the model wrote",
         "Benchmark's worked solution", "Model's answer", "Gold answer", "Code", "Flag", "Notes"],
        [7, 26, 45, 55, 70, 50, 14, 22, 26, 22, 40],
        rows,
        dropdowns={8: (SECOND_CODES, "Choose one of the four codes"),
                   9: (SECOND_FLAGS, "Choose a flag or leave it empty")},
        answer_cols={8, 9, 10}, freeze="C2", name=names["items"])
    if longs:
        long_entries(wb, f"Full text of the long entries. Read the whole entry, then answer on the '{names['items']}' tab.", longs,
                     name=names["long"])
    path = out / "failure_audit_second_reader" / f"second_reader_{who}.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    if standalone:
        wb.save(path)
    key_path = out / "failure_audit_second_reader" / "first_reader_key.csv"
    with open(key_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(key[0]))
        writer.writeheader()
        writer.writerows(key)
    return {"workbook": path, "rows": len(rows), "distinct_cases": distinct, "long": len(longs), "key": key_path}


# --------------------------------------------------------------------------------------------------
# 2. Literature audit of RiskCalcs calculators (#176)
# --------------------------------------------------------------------------------------------------
CONCERNS = ["replaced_by_guideline", "jurisdiction_dependent", "contested_coefficient",
            "use_specific_caveat", "newer_version_exists", "none_identified",
            "example_text_wrong", "code_differs_from_rule", "interpretation_incomplete", "statistic_implausible"]
REPRODUCES = ["yes", "no", "cannot_check"]


def stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Proportional by first specialty (largest remainder), then spread over input profiles in each stratum."""
    rng = random.Random(seed)
    strata = defaultdict(list)
    for r in sorted(rows, key=lambda r: int(r["riskcalc_id"])):
        strata[r["specialty_first"]].append(r)
    total = len(rows)
    quota = {s: n * len(v) / total for s, v in strata.items()}
    take = {s: int(q) for s, q in quota.items()}
    spare = n - sum(take.values())
    for s in sorted(quota, key=lambda s: (-(quota[s] - take[s]), s))[:spare]:
        take[s] += 1
    chosen = []
    for s in sorted(strata):
        pool = strata[s][:]
        rng.shuffle(pool)
        by_profile = defaultdict(list)
        for r in pool:
            by_profile[r["input_profile"]].append(r)
        order = sorted(by_profile)
        picked = []
        while len(picked) < take[s] and any(by_profile.values()):
            for p in order:
                if by_profile[p] and len(picked) < take[s]:
                    picked.append(by_profile[p].pop(0))
        chosen.extend(picked)
    return sorted(chosen, key=lambda r: (r["specialty_first"], int(r["riskcalc_id"])))


def split_computation(text: str) -> tuple[str, str]:
    prose, _, code = text.partition("```")
    return prose.strip(), ("```" + code).strip() if code else ""


# A second reader's recomputation of eleven of the thirty calculators (3 Nov): the dataset's own Python and
# worked example, read by hand. Not an answer key: the auditor still decides each row from the literature.
CROSS_CHECK = [
    ("C01", "CADILLAC", "code 18 (2+3+4+2+3+2+2); example says 15", "example_text_wrong; code_differs_from_rule",
     "TIMI is tested as `if timi_flow_grade:` (any non-zero value scores 2), the rule gives 2 points for TIMI 0-2."),
    ("C03", "ATRIA", "code 9 (3+3+2+1); example says 7", "example_text_wrong", "Band (high) is the same either way."),
    ("C04", "Frailty index", "0.4545; example says 0.45", "interpretation_incomplete",
     "The arithmetic is right. The odds ratio 1.33 to 46.33 is a range across specialty and complexity, not an "
     "interval, and no band exists for 0.45."),
    ("C10", "Esophageal lymph-node score", "code 13 (2+2+3+6); example says 11", "example_text_wrong",
     "Band (high) is the same either way."),
    ("C12", "HEHE-LT", "code 9.6 (4.8+2.6+2.2)", "interpretation_incomplete",
     "Possible sums 0, 2.2, 2.6, 4.8, 7.0, 7.4, 9.6; bands are 2 or less and 6 or higher, so 2.2, 2.6 and 4.8 have "
     "no band. The score adds hazard ratios; check the paper for how the points were defined."),
    ("C13", "Multidimensional frailty", "code 7; example says 7", "none found", "Consistent."),
    ("C16", "IPSET-thrombosis", "code 5 (1+2+2); example says 3", "example_text_wrong",
     "Band (above 2, high) is the same either way."),
    ("C19", "Pyelonephritis mortality", "code 17 (6+4+4+3); example says 14", "example_text_wrong",
     "Band (11 or more) is the same either way. The code adds 3 for prior antibiotics and 3 for immunosuppression; "
     "the prose describes one item (men: antibiotics, women: immunosuppression)."),
    ("C23", "Kaposi prognostic index", "code 7 (10-3-2+2); example says 6", "example_text_wrong",
     "Score 7 is not in the survival table (0, 5, 10, 15), so its interpretation is an interpolation."),
    ("C25", "IMDC", "code 3, example 3; written rule gives 4", "code_differs_from_rule",
     "The code tests time_to_treatment < 1 (years); the example passes 10 (months). Both 3 and 4 are poor risk."),
    ("C30", "SSI after pancreaticoduodenectomy", "code 1; example says 1", "check the paper",
     "The score is consistent. The risks 0%, 32% and 64% could not be checked from the library text."),
]


def cross_check_sheet(wb: Workbook, names: dict) -> None:
    rows = [[n, calc, check, kind, note] for n, calc, check, kind, note in CROSS_CHECK]
    items_sheet(wb, ["#", "Calculator", "What was recomputed", "Kind of problem", "Note"],
                [7, 30, 46, 36, 90], rows, dropdowns={}, answer_cols=set(), freeze="B2", name=names["cross"])


def build_riskcalcs_audit(out: Path, who: str, riskcalcs_path: Path, wb: Workbook | None = None,
                          prefix: str = "") -> dict:
    names = tab_names(prefix)
    proposal = [r for r in csv.DictReader(open(
        ROOT / "output/experiments/riskcalcs_inventory/riskcalcs_selection_proposal.csv", encoding="utf-8"))
        if r["tier"] == "core150"]
    assert len(proposal) == 150, len(proposal)
    records = json.load(open(riskcalcs_path, encoding="utf-8"))
    sample = stratified_sample(proposal, AUDIT_SAMPLE_SIZE, SAMPLE_SEED)
    rows, longs = [], []
    for i, r in enumerate(sample, start=1):
        number = f"C{i:02d}"
        rec = records[r["riskcalc_id"]]
        prose, code = split_computation(rec.get("computation", ""))
        interpretation = clean(rec.get("interpretation", ""))
        purpose = f'{clean(rec.get("purpose", ""))}\nEligibility: {clean(rec.get("eligibility", ""))}'
        example = clean(rec.get("example", ""))
        cells = {}
        for name, text in (("purpose", purpose), ("formula", prose), ("interpretation", interpretation),
                           ("example", example)):
            text = clean(text)
            if len(text) > CELL_LIMIT:
                longs.append((number, f"[{name}]\n{text}"))
                text = pointer(text, number, names["long"])
            cells[name] = text
        if code:
            longs.append((number, f"[Python function, for reference]\n{clean(code)}"))
        rows.append([number, r["riskcalc_id"], clean(rec["title"]), r["specialty_first"], cells["purpose"],
                     cells["formula"], cells["interpretation"], cells["example"],
                     "", "", "", "", "", "", "", "", ""])
    standalone = wb is None
    wb = wb or Workbook()
    read_me(wb, "Thirty calculators, one literature check", [
        ("p", f"Literature audit of RiskCalcs calculators (issue #176). One auditor ({who}), about 30 to 45 minutes "
              "per calculator, about 15 to 20 hours in all. You can stop and resume."),
        ("gap", ""),
        ("p", "RiskCalcs is a library of 2,164 clinical calculators that a language model wrote from PubMed papers. "
              "Its authors report that about 80 to 90 percent are correct, so some are wrong. Each row on the Items "
              "tab is one calculator from a fixed, stratified sample of 30 of the 150 we plan to use. Your job is to "
              "check each one against the literature, the same way the 55 MedCalc-Bench calculators were audited."),
        ("gap", ""),
        ("h", "Steps, for each row"),
        ("p", "1. Read the row: what the calculator is for, the formula as written, the interpretation, and the "
              "worked example (a patient note, the call, and the stated result). The Python function is on the "
              "'Long entries' tab if you want to check the code against the prose."),
        ("p", "2. Column B is the PubMed ID of the paper the calculator was built from. Find that paper (PubMed or "
              "the journal) and, if there is one, the current guideline for the same score."),
        ("p", "3. Compare: coefficients, cut-offs, units, who the score is for, and whether a newer version or a "
              "guideline replaced it."),
        ("p", "4. Re-do the example by hand from the formula. Does the stated result follow?"),
        ("p", "5. Fill the shaded columns."),
        ("gap", ""),
        ("h", "Concern type (column J, pick one)"),
        ("p", "replaced_by_guideline: a guideline body has withdrawn the score or replaced its formula."),
        ("p", "jurisdiction_dependent: the cut-offs or the recommended use differ by country or guideline body."),
        ("p", "contested_coefficient: a coefficient or correction factor is a convention, or is disputed."),
        ("p", "use_specific_caveat: valid only for a population or setting, and applying it elsewhere is doubtful."),
        ("p", "newer_version_exists: a newer version of the score exists, but the old one is not withdrawn."),
        ("p", "none_identified: you looked and found nothing wrong. This is a result, not a skip."),
        ("p", "example_text_wrong: the worked example states a result that does not follow from the formula, while "
              "the Python function does follow it."),
        ("e", "Example: the points add up to 18 and the example says 15."),
        ("p", "code_differs_from_rule: the Python function does not implement the rule as written, for instance a "
              "unit mismatch or a test that is true for the wrong values."),
        ("e", "Example: the rule says less than one year, the code tests time < 1 and the example passes 10 months."),
        ("p", "interpretation_incomplete: some possible scores fall in no band, or a band is missing."),
        ("e", "Example: bands are 2 or less and 6 or higher, and a sum of 4.8 is possible."),
        ("p", "statistic_implausible: a reported risk, odds ratio or interval cannot be right as stated."),
        ("e", 'If several apply, pick the most serious and mention the others in "Concern".'),
        ("gap", ""),
        ("p", "Reproduces the example (column M): yes if the stated result follows from the formula as written, no if "
              "it does not, cannot_check if the example is too vague to redo. Write your own number in column N."),
        ("p", "Python follows the rule (column Q): yes if the Python function on the 'Long entries' tab "
              "implements the formula and the cut-offs as written, no if it does not (units, a test that is true "
              "for the wrong values, an item counted twice), cannot_check if you cannot tell. Column M asks about "
              "the example's text; column Q asks about the code. Both can be no."),
        ("p", "Source (column L): a PMID, DOI or link for what you used. A concern without a source is not usable."),
        ("gap", ""),
        ("p", "By hand, no AI tools, otherwise the check is circular. You may search the literature and use a "
              "calculator or run the Python function to check arithmetic. Save the file and send it back when done."),
        ("i", "You are auditing the calculator, not the language models that will be tested on it."),
    ], name=names["readme"], subs=names["subs"])
    items_sheet(
        wb,
        ["#", "PubMed ID", "Calculator", "Specialty", "What it is for (as written)", "Formula (as written)",
         "Interpretation (as written)", "Worked example (as written)", "Intended use", "Concern type",
         "Guideline body, jurisdiction, date", "Source", "Reproduces the example", "Your result for the example",
         "Concern (one or two sentences)", "Notes", "Python follows the rule"],
        [7, 12, 34, 16, 45, 60, 45, 55, 18, 24, 30, 28, 18, 18, 55, 30, 18],
        rows,
        dropdowns={9: (CONCERNS, "Choose one concern type"),
                   12: (REPRODUCES, "Choose yes, no or cannot_check"),
                   16: (REPRODUCES, "Choose yes, no or cannot_check")},
        answer_cols={8, 9, 10, 11, 12, 13, 14, 15, 16}, freeze="D2",
        colors={9: {"none_identified": "1A7F37", "replaced_by_guideline": "B42318"},
                12: {"yes": "1A7F37", "no": "B42318", "cannot_check": "9A6700"},
                16: {"yes": "1A7F37", "no": "B42318", "cannot_check": "9A6700"}}, name=names["items"])
    long_entries(wb, "Full text of the long entries and the Python function of each calculator.", longs,
                 name=names["long"])
    if prefix:  # in the combined file only: the standalone auditor file stays free of the cross-check
        cross_check_sheet(wb, names)
    path = out / "riskcalcs_audit" / f"riskcalcs_audit_{who}.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    if standalone:
        wb.save(path)
    sample_path = out / "riskcalcs_audit" / "sample_30.csv"
    with open(sample_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["item", "riskcalc_id", "title", "specialty_first", "input_profile", "n_inputs", "citations"])
        for i, r in enumerate(sample, start=1):
            writer.writerow([f"C{i:02d}", r["riskcalc_id"], r["title"], r["specialty_first"], r["input_profile"],
                             r["n_inputs"], r["citations"]])
    return {"workbook": path, "rows": len(rows), "long": len(longs), "sample": sample_path,
            "specialties": Counter(r["specialty_first"] for r in sample)}


# --------------------------------------------------------------------------------------------------
# 3. Independent clinical bands (#167)
# --------------------------------------------------------------------------------------------------
AGREES = ["yes", "different_value", "cannot_find"]
MATTERS = ["yes", "depends", "no", "cannot_judge"]


def cutpoint_text(value: float, at_equal: bool) -> str:
    shown = f"{value:g}"
    side = "a value of exactly " + shown + (" counts as the higher band" if at_equal else " stays in the lower band")
    return f"{shown} ({side})"


def build_reference_bands(out: Path, who: str, thresholds_path: Path, wb: Workbook | None = None,
                          prefix: str = "") -> dict:
    names = tab_names(prefix)
    table = list(csv.DictReader(open(thresholds_path, encoding="utf-8")))
    rows = []
    n = 0
    for t in table:
        points = [float(x) for x in t["cutpoints"].split(";") if x.strip()]
        equal = [x.strip().lower() == "true" for x in t["higher_at_equal"].split(";") if x.strip()]
        for k, (point, at_equal) in enumerate(zip(points, equal), start=1):
            n += 1
            basis = t["basis"].replace("repository formula catalogue", "the formula text given to the models")
            rows.append([f"B{n:02d}", t["calculator_name"], f"cut-point {k} of {len(points)}",
                         cutpoint_text(point, at_equal), basis, "", "", "", "", "", ""])
    standalone = wb is None
    wb = wb or Workbook()
    read_me(wb, "Which cut-points matter clinically", [
        ("p", f"Clinical bands for the error analysis (issue #167). Rater: {who}. About 3 to 5 minutes per row; "
              "the task needs at least one rater with clinical training. Two raters work separately."),
        ("gap", ""),
        ("p", "When a language model gets a calculator wrong, we want to know how wrong. One simple proxy: did the "
              "wrong answer fall on the other side of a cut-point that changes the category (for example BMI "
              "below or above 25)? We took these cut-points from the text the models were shown, so they are not "
              "independent of the task. Each row on the Items tab is one cut-point. Please judge it from "
              "independent sources and from clinical practice."),
        ("gap", ""),
        ("h", "For each row"),
        ("p", "1. Find an independent source for this calculator's cut-point (the original paper, a guideline, or "
              "a reference such as MDCalc). Column F: does it agree with ours? yes, different_value (write the value "
              "in column G with the source), or cannot_find."),
        ("p", "2. Column H: if a patient's result landed on the other side of this cut-point because of an error, "
              "would the recommended management change? yes, depends (it depends on context, say what in Notes), "
              "no, or cannot_judge."),
        ("e", 'Example: an error that moves a CURB-65 score from 1 to 2 can change the setting of care (yes). An '
              'error that moves a BMI from 24.9 to 25.1 rarely does on its own (no).'),
        ("p", "3. Column I (optional): how large an error, in the calculator's own units or in percent, would be "
              "enough to change management."),
        ("p", "4. Column J (optional): a cut-point that matters but is missing from our list for this calculator."),
        ("gap", ""),
        ("p", "By hand, no AI tools. You may use the literature and clinical references. Work alone: do not "
              "compare with the other rater until both have submitted. Save the file and send it back when done."),
        ("i", "You are judging the cut-points, not the language models."),
    ], name=names["readme"], subs=names["subs"])
    items_sheet(
        wb,
        ["#", "Calculator", "Which cut-point", "Our cut-point", "Where our text got it", "Independent source agrees",
         "Independent value and source", "Crossing it changes management", "Error size that matters",
         "A cut-point that is missing", "Notes"],
        [7, 38, 16, 36, 40, 18, 40, 18, 28, 36, 30],
        rows,
        dropdowns={5: (AGREES, "Choose yes, different_value or cannot_find"),
                   7: (MATTERS, "Choose yes, depends, no or cannot_judge")},
        answer_cols={5, 6, 7, 8, 9, 10}, freeze="C2",
        colors={7: {"yes": "B42318", "depends": "9A6700", "no": "1A7F37"}}, name=names["items"])
    path = out / "reference_bands" / f"reference_bands_{who.split()[0]}.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    if standalone:
        wb.save(path)
    return {"workbook": path, "rows": len(rows), "calculators": len(table)}


def build_combined(out: Path, second_reader: str, auditor: str, raters: list[str], riskcalcs_path: Path,
                   thresholds_path: Path) -> dict:
    """All three tasks in one workbook: a general "Read me first" tab, then three tabs per task."""
    wb = Workbook()
    read_me(wb, "BODHI-Medcalc: manual review tasks", [
        ("p", "This file gathers the tasks that have to be done by hand and without AI tools. Each task has its own "
              "tabs, named with the issue number: a Read me tab (what to do, what each code means, what is not being "
              "judged), an Items tab with dropdown answers and a Notes column, and, where a text does not fit a "
              "cell, a Long entries tab. Use only the tabs of your own task."),
        ("gap", ""),
        ("h", "Who does what"),
        ("p", f"151 · Second reader of the failure audit (issue #151): {second_reader}. 9 rows (7 distinct cases, two of "
              "them run under two seeds), under an hour. Tabs: 151 Read me, 151 Items, 151 Long entries."),
        ("p", f"176 · Literature audit of RiskCalcs calculators (issue #176): {auditor}. 30 calculators from a fixed "
              "stratified sample, 30 to 45 minutes each. Tabs: 176 Read me, 176 Items, 176 Long entries. The 176 Cross-check "
              "tab is a second reader's recomputation of 11 of the 30; open it only after you have filled the row."),
        ("p", f"167 · Clinical bands for the error analysis (issue #167): {raters[0]} and a second rater still to be "
              "defined. 27 cut-points, 3 to 5 minutes each. The two raters work separately, so each "
              "one answers on their own copy of the 167 tabs. Tabs: 167 Read me, 167 Items."),
        ("p", "185 · Check of the synthetic patient notes (issue #185): Sahil, Zack, Kaan and Urvik, 25 notes each. "
              "This task has its own workbooks, handcheck_A.xlsx to handcheck_D.xlsx (PR #204), and is not in this file."),
        ("gap", ""),
        ("h", "Rules for every task"),
        ("p", "By hand, no ChatGPT, Claude, Gemini or any other AI tool: the material was written by a model, and "
              "checking it with another one defeats the purpose."),
        ("p", "Work alone. Do not discuss an item with its other reader until both have submitted."),
        ("p", "Save often; you can stop and resume. Send the file back when done, and put questions in the issue."),
        ("i", "Each task judges the material, not the language models."),
    ])
    build_second_reader(out, second_reader, wb=wb, prefix="151 ")
    build_riskcalcs_audit(out, auditor, riskcalcs_path, wb=wb, prefix="176 ")
    build_reference_bands(out, f"{raters[0]} or the second rater", thresholds_path, wb=wb, prefix="167 ")
    path = out / "BODHI_manual_review.xlsx"
    wb.save(path)
    return {"workbook": path, "tabs": wb.sheetnames}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--riskcalcs", type=Path,
                        default=ROOT / "output/experiments/riskcalcs_inventory/riskcalcs.json.cache")
    parser.add_argument("--thresholds", type=Path, default=ROOT / "analysis/reference_band_thresholds.csv")
    parser.add_argument("--second-reader", default="Zack")
    parser.add_argument("--auditor", default="Kaan")
    parser.add_argument("--raters", nargs="+", default=["Angelo", "rater2"])
    args = parser.parse_args()
    print(build_second_reader(args.out, args.second_reader))
    print(build_riskcalcs_audit(args.out, args.auditor, args.riskcalcs))
    for who in args.raters:
        print(build_reference_bands(args.out, who, args.thresholds))
    print(build_combined(args.out, args.second_reader, args.auditor, args.raters, args.riskcalcs, args.thresholds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
