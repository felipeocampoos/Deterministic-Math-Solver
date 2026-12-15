# Manual and clinician reviews: status and results (12 Dec 2026)

Every review is back. The raw files are under `gpt_and_med_lm_evaluation/annotation/returned/`, unchanged. The tables
are made by `analysis/clinician_reviews.py`, with tests in `tests/test_clinician_reviews.py`.

These outputs do not change anything in the primary analysis: no gold value, band, annotation or supplement table.

## Who did what

| Task | Issue | Reviewer(s) | Returned | Raw file |
|---|---|---|---|---|
| Reference-band cut-points | #247 / #167 | Angelo Antonio Talio (Consalvo000) | 18 Nov | `247_Angelo.md` |
| | | Tjasa Zaletel (zaletelt) | 11 Dec | `247_Tjasa.md` |
| | | Feras Fayez, rater 2 on the #167 sheet | 12 Dec | `BODHI_manual_review_Feras.xlsx` |
| Correct but crossing a band | #282 follow-up | Angelo (reader A), Urvik (reader B); Kaan merged; Feras adjudicated | 12 Dec | `band_crossing_merged_Kaan_Feras.xlsx` + `band_crossing_key.csv` |
| Failure audit, extra reader | #151 | Feras Fayez | 12 Dec | `BODHI_manual_review_Feras.xlsx`, tab 151 |
| RiskCalcs literature audit | #176 | Feras Fayez | 12 Dec | `BODHI_manual_review_Feras.xlsx`, tab 176 |

## 1. Reference-band cut-points (three clinicians, 13 families)

Output: `error_severity/reference_band_rater_{verdicts,agreement}.csv`.

| Family | Angelo | Tjasa | Feras | Majority |
|---|---|---|---|---|
| Anion gap | change | change | change | **change**, unanimous |
| Wells DVT | change | change | change | **change**, unanimous |
| Wells PE | change | change | keep | change, 2 of 3 |
| FIB-4 | keep | change | keep | keep, 2 of 3 |
| HAS-BLED | keep | (blank) | keep | keep |
| BMI, FENa, QTc, CURB-65, Centor, Child-Pugh, PERC, SIRS | keep | keep | keep | keep, unanimous |

The five QTc formulas count as one family.

| Comparison | Families | Agree | % | κ |
|---|---|---|---|---|
| Angelo vs Tjasa | 12 | 11 | 91.7 | 0.80 (Cohen) |
| Angelo vs Feras | 13 | 12 | 92.3 | 0.76 (Cohen) |
| Tjasa vs Feras | 12 | 10 | 83.3 | 0.57 (Cohen) |
| All three | 12 | 10 | 83.3 | 0.70 (Fleiss) |

Caveats:
- No review is blind to the current bands, because the templates show them.
- Feras answered per cut-point. His family verdict is our reading of his 27 rows: `different_value` on the decision
  cut-point counts as a change. Those 27 rows as filled are in `reference_band_rater2_feras.csv`.

The revised cut-points match across reviewers:
- **Anion gap.** The decision cut-point is the upper limit, and the lower limit (8) drives no decision.
  - Angelo and Tjasa give >12 without K+; Tjasa gives >16 with K+.
  - Feras gives about 11 with ion-selective electrodes (PMC3681403).
- **Wells DVT.** The two-tier >=2 ("likely"). Angelo, Tjasa (NICE NG158) and Feras (Wells 2003 NEJM) agree.
- **Wells PE.** The two-tier >4 (Angelo; Tjasa citing NICE NG158). Feras keeps 2 and 6 and notes that risk rises with
  every point.

Source candidates for the paper's `\authortodo`:

| Family | Source | Given by |
|---|---|---|
| Anion gap | Kraut & Madias, CJASN 2007 | Angelo |
| | RCEM poisoning guidance 2025 | Tjasa |
| | PMC3681403 | Feras |
| Wells DVT / Wells PE | NICE NG158 tables 1 and 2 | Tjasa |
| | Wells 2003 NEJM and Wells 2000 | Feras |
| QTc >500 | AHA/ACCF/HRS 2009 and ESC 2015 | Feras |
| | NHS SPS and BHRS 2019 | Tjasa |

Other points raised (useful for Limitations, nothing changed):
- BMI: NICE lowers the cut-points by 2.5 for some ethnic groups (Tjasa, Feras).
- HAS-BLED: replaced by ORBIT in NICE NG196 (Tjasa, Feras).
- Centor: NICE uses the unmodified Centor or FeverPAIN (Tjasa, Feras).
- SIRS: rarely decides anything in the UK, where NEWS2 is used (Tjasa).
- QTc: 500 ms holds for both sexes, and sex matters only for the lower limits (Tjasa).

## 2. Correct-but-crossing check

Output: `error_severity/correct_band_crossing_adjudicated.csv`.

There are 6 blinded items covering 17 case-seed rows. All are Open-book (A3) answers that are scored correct but
fall on the other side of the 500 ms QTc cut-point from gold, in two cases.

| Item | Gold → answer (ms) | Model | Rows | Angelo | Urvik | Final |
|---|---|---|---|---|---|---|
| X1 | 498.75 → 502.25 (Hodges) | Phi-3.5 | 5 | no | yes | **yes** (adjudicated) |
| X2 | 500.04 → 499.38 (Fridericia) | Qwen | 3 | no | no | no |
| X3 | 500.04 → 480.40 | Mistral | 3 | yes | yes | **yes** |
| X4 | 500.04 → 499.35 | Qwen | 1 | no | no | no |
| X5 | 500.04 → 499.48 | Qwen | 1 | no | no | no |
| X6 | 500.04 → 497.90 | Phi-3.5 | 4 | no | no | no |

- The readers agree on 5 of 6 items (κ 0.57).
- Feras adjudicated X1 as "yes". With high risk defined at 500 ms, the answer moves the patient into the high-risk
  group, although changing management is a separate decision. Source: Johnson & Ackerman, Br J Sports Med 2009,
  doi:10.1136/bjsm.2008.054734 (PMC3940069).
- **Final: 2 of 6 items, 8 of 17 case-seed rows, change the risk category, all from Open-book. Program-Solve has
  none.**
- Feras's broader point: QTc risk is continuous, and the binary cut-point is a proxy. Tjasa also notes sex-specific
  lower limits (440–450 ms in men, 460–470 ms in women) with their own action, dose reduction.

## 3. Failure audit (#151): Feras as an extra reader

Output: `failure_audit/extra_reader_feras.csv`. There are 9 rows, which are 7 distinct cases: R03/R04 and R06/R08
are the same case at two seeds.

| Item | Committed code (after second-reader resolution) | Feras |
|---|---|---|
| R01 GCS | wrong branch | incorrect formula translation. Both say eye opening to voice is 3, not 2. |
| R02 Centor | wrong variables or units, no convention flag | none fits + formula underspecified (tonsillar finding inferred) |
| R03–R09 Centor/FeverPAIN | wrong variables or units + benchmark-convention flag (unmentioned cough) | none fits + formula underspecified |

- Feras independently attributes the 7 convention-flagged rows to an unstated rule, not to the program. This
  supports the paper's "7 of 120 traced to an unstated benchmark convention". His underspecified flag matches our
  convention flag on 8 of 9 rows; R02 is the extra one.
- Strict category agreement is 0 of 9, because he uses "none fits" where we keep the category and add the flag.
- The committed codes and Tables S15/S15b are not changed. This reading is supporting evidence only.

## 4. RiskCalcs literature audit (#176): reference only

Output: `riskcalcs_audit/riskcalcs_audit_feras{,_summary}.csv`. RiskCalcs is not in the journal draft, and #176 is
parked, so nothing here goes into the paper.

- Concern types over the 30 calculators:

  | Concern type | Count |
  |---|---|
  | none_identified | 12 |
  | use_specific_caveat | 7 |
  | contested_coefficient | 6 |
  | replaced_by_guideline | 3 |
  | newer_version_exists | 2 |

- The worked example reproduces in 22, does not in 7 (C01, C03, C10, C16, C19, C23, C25) and cannot be checked in 1
  (C12).
- Feras received an earlier version of the sheet. It has no "Python follows the rule" column and no "176 Cross-check"
  tab.

## What goes into the paper

- **Limitations.**
  - The single-clinician sentence becomes three clinicians: agreement as above, unanimous change for Anion gap and
    Wells DVT, Wells PE by majority, and the FIB-4 age-dependent proposal noted.
  - Cite the sources for the three revised cut-points.
- **Correct-but-crossing.**
  - 2 of 6 items (8 of 17 rows) change the risk category, all from Open-book.
  - Two readers agree on 5 of 6 (κ 0.57), with one item adjudicated.
  - Add a sentence that band crossing is a binary proxy for a continuous risk (Johnson & Ackerman 2009).
- **Not in the paper:** the #176 audit. The #151 extra reading is optional supporting evidence for the
  convention finding.
