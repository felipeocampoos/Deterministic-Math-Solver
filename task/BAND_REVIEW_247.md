# Clinician review of the reference bands (#247)

One clinician (Angelo Antonio Talio, posted by Consalvo000 on 18 Nov 2026) answered the template of #247 for all 13
families (the five QTc formulas count as one). The issue asks for at least one clinician and names a second, not yet
assigned: **#247 stays open**. The review is not blind to the current bands (the template shows them).

Data: `analysis/reference_band_clinician_review.csv` (one row per calculator, 17). Sensitivity:
`analysis/reference_band_clinician.py` -> `output/experiments/error_severity/reference_band_clinician_sensitivity.csv`.
The primary analysis (`analysis/reference_band_thresholds.csv` and every `reference_band_*.csv`) is unchanged and was
checked byte-identical after regeneration.

## Verdicts

| Family | Verdict | Decision cut-point named | Smallest change | Confidence |
|---|---|---|---|---|
| Anion gap | **change** | single cut-point >12 mEq/L; 8 drives no routine decision | 2 mEq/L | Medium |
| BMI | keep | mainly >=30 (drug therapy); 25 rarely changes management | 0.5 kg/m2 | High |
| FIB-4 | keep | 1.30 and 2.67 | 0.1 | High |
| FENa | keep | 1 and 2 (supports, does not decide) | 0.3 pp near 1% | Medium |
| QTc (5 formulas) | keep | >500 ms, no sex adjustment | 10 ms | High |
| CURB-65 | keep | 2 and 3 ("ICU" fits 4-5 better than 3) | 1 point | High |
| Centor | keep | 2 and 4 (the >=4 action is guideline-dependent) | 1 point | Medium |
| Child-Pugh | keep | 7 and 10 | 1 point | High |
| HAS-BLED | keep | >=3 (intensity of follow-up, not whether to anticoagulate) | 1 point | Medium |
| PERC | keep | 0 vs >=1 (only in the low pretest population) | 1 criterion | High |
| SIRS | keep | >=2 (screening only since Sepsis-3) | 1 criterion | Medium |
| Wells DVT | **change** | two-tier >=2 (likely); the current bands mix the 1997 three-tier and 2003 two-tier versions | 1 point | High |
| Wells PE | **change** | two-tier >4 (likely); the three-tier 2;6 bands are correct but the decision is at 4 | 1.5 points | High |

## Sensitivity (pooled over the four checkpoints and the arms with a reference band)

| Calculator, revised cut-points | Wrong, scorable rows | Crossings now | Crossings revised |
|---|---|---|---|
| Anion Gap, >12 only | 289 | 206 (71.3%) | 206 (71.3%) |
| Wells DVT, >=2 only | 595 | 223 (37.5%) | 215 (36.1%) |
| Wells PE, >4 only | 511 | 292 (57.1%) | 190 (37.2%) |
| Wells PE, 2;4;6 (three tiers plus the decision cut-point) | 511 | 292 (57.1%) | 379 (74.2%) |

Anion gap and Wells DVT hardly move. Wells PE does, in either direction depending on whether the decision cut-point
replaces the three tiers or is added to them, so any sentence about crossings for Wells PE should name the band set.
Per checkpoint and arm rows are in the CSV, with `low_n` marked.

## What the paper may say

"One clinician confirmed the cut-points of 10 of 13 families and proposed decision cut-points for the other three; with
those, the reference-band crossing rate of Anion Gap and Wells DVT is essentially unchanged and that of Wells PE depends
on the band set (sensitivity table)." Do not call the bands independently validated: one reviewer, not blind.

## Data flags raised by the reviewer (benchmark gold values; nothing edited)

| Calculator | Case id | Gold value | Reviewer's comment |
|---|---|---|---|
| Anion Gap | usmle-6934:540 | -9 mEq/L | physiologically implausible (artifact, bromide/iodide, lipemia) |
| QTc Bazett | 10:190 | 179.8 ms | implausible, probably extreme RR inputs |
| QTc Rautaharju | 15:735 | 805.2 ms | implausible, probably extreme RR inputs |

Wells PE: the largest gold value in the test set is 5.5, so the "high" band (>6) never occurs. The gold values above are
those in the benchmark data the runs read (not checked against the original release). If a gold value is wrong it is
wrong for every arm, so the paired contrasts are unaffected but absolute accuracies on those cases are. Suggested: leave as is, report to the benchmark authors, and mention in the
limitations if the cases are kept.

## Update, 12 Dec 2026: second and third reviewer

Two more clinicians answered: Tjasa Zaletel on #247 (11 Dec, same template) and Feras Fayez on the #167 sheet as
rater 2 (12 Dec, per cut-point; his family verdict is derived from the 27 rows). Neither saw the other reviews, but
both saw the current bands (the templates show them), so the review is still not blind to the bands. Data:
`analysis/reference_band_clinician_review_{tjasa,feras}.csv`; agreement: `analysis/clinician_reviews.py` ->
`error_severity/reference_band_rater_{verdicts,agreement}.csv`. Full write-up: `task/CLINICIAN_REVIEWS.md`.

- Unanimous change: Anion gap and Wells DVT (two-tier >=2). Unanimous keep: BMI, FENa, QTc, CURB-65, Centor,
  Child-Pugh, PERC, SIRS. HAS-BLED keep (Tjasa left the verdict blank; her text matches >=3).
- Split: Wells PE change 2 of 3 (Feras keeps 2 and 6: risk is continuous); FIB-4 keep 2 of 3 (Tjasa: single
  age-dependent cut, <1.3 or <2.0 at 65+, BSG 2026).
- Agreement on family verdicts: Angelo-Tjasa 11/12 (kappa 0.80), Angelo-Feras 12/13 (0.76), Tjasa-Feras 10/12
  (0.57); all three 10/12, Fleiss kappa 0.70.
- The sensitivity table is unchanged: Tjasa's revised cut-points equal Angelo's (Anion gap >12 without K+, Wells
  DVT >=2, Wells PE >4); Feras puts the anion-gap upper limit at about 11 (ion-selective electrodes), not run.

## Still open

- Whether the journal draft should present Wells PE under the decision cut-point (two-tier) rather than the three tiers.
- #247 can be closed once the paper text is updated (three reviewers).
