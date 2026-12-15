# Manual (no-AI) review sheets

`make_manual_sheets.py` builds one workbook per task, in the layout of Sebastian's review sheets
("Read me first", "Items" with dropdown answers, "Long entries" where a text does not fit a cell).
The synthetic-note hand check (#185) has its own workbooks, `handcheck_A..D.xlsx`, on PR #204.

| Folder | Issue | Workbook | Rows | Who |
|---|---|---|---|---|
| `failure_audit_second_reader/` | #151 | `second_reader_<name>.xlsx` | 9 rows, 7 distinct cases | one reader, blind to the first reader |
| `riskcalcs_audit/` | #176 | `riskcalcs_audit_<name>.xlsx` | 30 | one auditor; `sample_30.csv` is the stratified sample (seed 20261029) |
| `reference_bands/` | #167 | `reference_bands_<name>.xlsx` | 27 | two raters, one file each, at least one clinician |

`failure_audit_second_reader/second_reader_Sahil.csv` is the returned second read (Sahil Kapadia, #151, 16 Nov 2026; verbatim comment in `second_reader_Sahil.md`); `build_supplement_tables.py` reads its agreement with the first reader for Table S15b. `failure_audit_second_reader/first_reader_key.csv` holds the first reader's category and is not in the
workbook, so the second reading stays independent; it is what agreement is scored against. The nine rows are
seven distinct cases (R03/R04 and R06/R08 are the same case under two seeds): `case_key` in the key marks them, and
agreement is computed per case, not per row, so the repeats are not counted twice.

The RiskCalcs sheet has four concern types beyond the original six (`example_text_wrong`, `code_differs_from_rule`,
`interpretation_incomplete`, `statistic_implausible`) and a column "Python follows the rule" next to "Reproduces the
example", because the two questions have different answers (an example can misstate a result the code gets right;
the code can differ from the written rule while agreeing with its own example). The combined workbook also has a
"176 Cross-check" tab: a second reader's hand recomputation of 11 of the 30 (3 Nov), not an answer key.
`analysis/riskcalcs_example_consistency.py` measures the first question over every RiskCalcs entry.
The bands sheet reads `analysis/reference_band_thresholds.csv` as on PR #190 (Wells DVT has both
boundaries, 27 cut-points); rebuild it after that PR merges if the table changes.

    python annotation/make_manual_sheets.py [--riskcalcs PATH] [--thresholds PATH] \
        [--second-reader NAME] [--auditor NAME] [--raters NAME NAME]
