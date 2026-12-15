# MDCalc-Bench Decimal Precision & Format Replay

Zero-model-call rescore of committed MedCalc-Bench Verified per-case CSVs (1,100 cases x 5 seeds = 5,500 rows per arm; 55 calculators: 34 decimal / 680 cases, 18 integer / 360 cases, 3 date / 60 cases). Integer and date scoring match `run_medcalc_bench_free_text.score_prediction` verbatim and are invariant across rules.

## Headline takeaway: output-precision format dominates `displayed_half_ulp`

- **Do not read `displayed_half_ulp` as pure arithmetic tolerance sensitivity.** In MedCalc-Bench Verified, 352 of the 680 decimal cases (51.8%) store 5 decimal places in `ground_truth_answer` (e.g. `354.44444`) and 171 (25.1%) store 1, so prose answers in Open-book arithmetic (A3) rounded to 0, 1, or 2 decimals fail `displayed_half_ulp` even when correctly rounded, whereas Program-Solve (E4) returns full Python floats.
- Across all 10 primary checkpoints, **85.8% to 98.5%** of A3 rows that pass `published_5pct` yet fail `displayed_half_ulp` have fewer decimal places than `ground_truth_answer`, against **22.2% to 56.0%** for E4.
- Adding a precision-matched control rule (`own_precision`: `ROUND_HALF_UP` at `min(d_pred, d_gt)` decimal places, lenient on very coarse predictions) removes most of the +20 to +30 pp jump seen under `displayed_half_ulp` for 6 of 10 primary checkpoints (for example, decimal-row E4 - A3 moves from +35.03 pp under `displayed_half_ulp` to +10.74 pp under `own_precision` on Qwen2.5-7B; +39.79 pp under `displayed_half_ulp` to +12.68 pp under `own_precision` on Qwen2.5-32B-AWQ; +41.03 pp under `displayed_half_ulp` to -11.47 pp under `own_precision` on gpt-oss-120b); the reduction is a third or less for Qwen2.5-Coder-7B, Mistral-7B-v0.3 and Phi-3.5-mini (and 43% for MedGemma-4B-it). The `own_precision` decimal gap is larger than the `published_5pct` gap for 8 of 10 checkpoints.
- Large E4 losses under `displayed_half_ulp` on the five QTc calculators (`QTc Bazett Calculator`, `QTc Fridericia Calculator`, `QTc Framingham Calculator`, `QTc Hodges Calculator`, `QTc Rautaharju Calculator`), `Ideal Body Weight`, `Adjusted Body Weight`, and `Steroid Conversion Calculator` are consistent with intermediate rounding or different constants in the benchmark's gold computation rather than model calculation error; the replay places those losses in the 4th-5th decimal and does not identify the cause.
- `displayed_half_ulp` vs `displayed_round_half_up` differ only on boundary ties: qwencoder (A3 33.84% vs 33.82%).

## Format-flip decomposition and precision-matched control (decimal rows, 680 cases x 5 seeds = 3,400 rows)

| Checkpoint | Comparator | A3 flips | A3 fewer decimals | E4 flips | E4 fewer decimals | Dec E4-A3 (5%) | Dec E4-A3 (half-ULP) | Dec E4-A3 (`own_precision`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B | E4 vs A3 | 1758 | 96.2% (1691) | 800 | 28.4% (227) | +6.85 | +35.03 | +10.74 |
| Qwen2.5-32B-AWQ | E4 vs A3 | 1844 | 94.3% (1739) | 745 | 27.5% (205) | +7.47 | +39.79 | +12.68 |
| Qwen2.5-Coder-7B | E4 vs A3 | 1715 | 96.7% (1659) | 761 | 48.4% (368) | +6.88 | +34.94 | +25.03 |
| Qwen2.5-72B-AWQ | E4 vs A3 | 1844 | 93.5% (1724) | 725 | 23.4% (170) | +7.41 | +40.32 | +9.56 |
| Mistral-7B-v0.3 | E4 vs A3 | 939 | 87.0% (817) | 377 | 56.0% (211) | -6.15 | +10.38 | +9.12 |
| Phi-3.5-mini | E4 vs A3 | 1469 | 85.8% (1260) | 585 | 28.9% (169) | +3.41 | +29.41 | +21.53 |
| Llama-3.1-8B | E4 vs A3 | 1591 | 94.0% (1496) | 594 | 31.1% (185) | -11.56 | +17.76 | +1.62 |
| MedGemma-4B-it | E4 vs A3 | 1292 | 90.7% (1172) | 496 | 22.2% (110) | +4.94 | +28.35 | +18.38 |
| MedGemma-27B-text-it | E4 vs A3 | 1847 | 97.8% (1806) | 659 | 29.3% (193) | +8.74 | +43.68 | +6.47 |
| gpt-oss-120b | E4@8192 vs A3full | 2198 | 98.5% (2165) | 785 | 28.0% (220) | -0.53 | +41.03 | -11.47 |
| gpt-oss-120b (same-stack A3) | E4@8192 vs A3full_rule | 2180 | 98.4% (2145) | 785 | 28.0% (220) | -0.12 | +40.91 | -11.59 |

## Cross-check against committed verdicts and re-extraction

- `published_5pct` from committed `parsed_prediction` vs committed `is_correct` mismatches: 0 across all 121,000 scored arm-rows.
- Re-extracting `raw_prediction` via current `extract_answer_numeric` (exponent-aware) changes 11 verdicts under `published_5pct`, 6 under `displayed_half_ulp`, 6 under `displayed_round_half_up`, and 185 under `own_precision`.
- Arms with scientific-notation re-extraction diffs: qwen E4 (5%=2, half-ULP=2, round-half-up=2, own_precision=2); qwen A3 (5%=0, half-ULP=0, round-half-up=0, own_precision=8); qwen32b A3 (5%=0, half-ULP=0, round-half-up=0, own_precision=37); qwencoder A3 (5%=0, half-ULP=0, round-half-up=0, own_precision=26); qwen72b A3 (5%=0, half-ULP=0, round-half-up=0, own_precision=17); mistral E4 (5%=5, half-ULP=0, round-half-up=0, own_precision=0); mistral A3 (5%=0, half-ULP=0, round-half-up=0, own_precision=5); phi35 A3 (5%=0, half-ULP=0, round-half-up=0, own_precision=5); llama A3 (5%=0, half-ULP=0, round-half-up=0, own_precision=27); medgemma4b A3 (5%=0, half-ULP=0, round-half-up=0, own_precision=15); medgemma27b E4 (5%=4, half-ULP=4, round-half-up=4, own_precision=4); medgemma27b A3 (5%=0, half-ULP=0, round-half-up=0, own_precision=39).

## Full gap table (E4 - A3, all 1,100 cases, 55 calculator clusters, 10,000 bootstrap draws)

| Checkpoint | Comparator | Rule | A3 (%) | E4 (%) | Diff (pp) | Cluster 95% CI | Cluster perm p |
|---|---|---|---:|---:|---:|---|---:|
| Qwen2.5-7B | E4 vs A3 | published_5pct | 72.02 | 75.31 | +3.29 | [-3.49, 10.38] | 0.3699 |
| Qwen2.5-7B | E4 vs A3 | displayed_half_ulp | 40.05 | 60.76 | +20.71 | [11.22, 30.53] | 0.0002 |
| Qwen2.5-7B | E4 vs A3 | displayed_round_half_up | 40.05 | 60.76 | +20.71 | [11.22, 30.53] | 0.0002 |
| Qwen2.5-7B | E4 vs A3 | own_precision | 57.85 | 63.55 | +5.69 | [-2.75, 14.47] | 0.2147 |
| Qwen2.5-32B-AWQ | E4 vs A3 | published_5pct | 83.47 | 90.53 | +7.05 | [0.47, 14.60] | 0.0554 |
| Qwen2.5-32B-AWQ | E4 vs A3 | displayed_half_ulp | 49.95 | 76.98 | +27.04 | [16.95, 37.64] | 0.0001 |
| Qwen2.5-32B-AWQ | E4 vs A3 | displayed_round_half_up | 49.95 | 76.98 | +27.04 | [16.95, 37.64] | 0.0001 |
| Qwen2.5-32B-AWQ | E4 vs A3 | own_precision | 69.62 | 79.89 | +10.27 | [2.35, 18.96] | 0.0206 |
| Qwen2.5-Coder-7B | E4 vs A3 | published_5pct | 65.02 | 77.98 | +12.96 | [5.38, 20.80] | 0.0013 |
| Qwen2.5-Coder-7B | E4 vs A3 | displayed_half_ulp | 33.84 | 64.15 | +30.31 | [21.11, 39.75] | 0.0001 |
| Qwen2.5-Coder-7B | E4 vs A3 | displayed_round_half_up | 33.82 | 64.15 | +30.33 | [21.13, 39.75] | 0.0001 |
| Qwen2.5-Coder-7B | E4 vs A3 | own_precision | 45.96 | 70.15 | +24.18 | [16.40, 32.22] | 0.0001 |
| Qwen2.5-72B-AWQ | E4 vs A3 | published_5pct | 83.44 | 90.62 | +7.18 | [-0.65, 15.25] | 0.0886 |
| Qwen2.5-72B-AWQ | E4 vs A3 | displayed_half_ulp | 49.91 | 77.44 | +27.53 | [17.42, 37.89] | 0.0001 |
| Qwen2.5-72B-AWQ | E4 vs A3 | displayed_round_half_up | 49.91 | 77.44 | +27.53 | [17.42, 37.89] | 0.0001 |
| Qwen2.5-72B-AWQ | E4 vs A3 | own_precision | 71.75 | 80.25 | +8.51 | [0.29, 17.05] | 0.0554 |
| Mistral-7B-v0.3 | E4 vs A3 | published_5pct | 39.05 | 31.44 | -7.62 | [-16.42, 1.40] | 0.1022 |
| Mistral-7B-v0.3 | E4 vs A3 | displayed_half_ulp | 21.98 | 24.58 | +2.60 | [-5.29, 10.42] | 0.5191 |
| Mistral-7B-v0.3 | E4 vs A3 | displayed_round_half_up | 21.98 | 24.58 | +2.60 | [-5.29, 10.42] | 0.5191 |
| Mistral-7B-v0.3 | E4 vs A3 | own_precision | 25.51 | 27.33 | +1.82 | [-5.89, 9.42] | 0.6523 |
| Phi-3.5-mini | E4 vs A3 | published_5pct | 52.98 | 57.13 | +4.15 | [-3.56, 12.22] | 0.3171 |
| Phi-3.5-mini | E4 vs A3 | displayed_half_ulp | 26.27 | 46.49 | +20.22 | [10.89, 29.75] | 0.0001 |
| Phi-3.5-mini | E4 vs A3 | displayed_round_half_up | 26.27 | 46.49 | +20.22 | [10.89, 29.75] | 0.0001 |
| Phi-3.5-mini | E4 vs A3 | own_precision | 33.62 | 48.96 | +15.35 | [7.15, 23.60] | 0.0005 |
| Llama-3.1-8B | E4 vs A3 | published_5pct | 60.87 | 54.29 | -6.58 | [-16.42, 3.64] | 0.2167 |
| Llama-3.1-8B | E4 vs A3 | displayed_half_ulp | 31.95 | 43.49 | +11.55 | [2.18, 20.75] | 0.0160 |
| Llama-3.1-8B | E4 vs A3 | displayed_round_half_up | 31.95 | 43.49 | +11.55 | [2.18, 20.75] | 0.0160 |
| Llama-3.1-8B | E4 vs A3 | own_precision | 44.64 | 46.20 | +1.56 | [-7.75, 11.02] | 0.7557 |
| MedGemma-4B-it | E4 vs A3 | published_5pct | 48.91 | 54.62 | +5.71 | [-2.85, 14.00] | 0.1927 |
| MedGemma-4B-it | E4 vs A3 | displayed_half_ulp | 25.42 | 45.60 | +20.18 | [10.65, 29.53] | 0.0004 |
| MedGemma-4B-it | E4 vs A3 | displayed_round_half_up | 25.42 | 45.60 | +20.18 | [10.65, 29.53] | 0.0004 |
| MedGemma-4B-it | E4 vs A3 | own_precision | 33.04 | 47.05 | +14.02 | [5.22, 22.64] | 0.0029 |
| MedGemma-27B-text-it | E4 vs A3 | published_5pct | 80.07 | 83.47 | +3.40 | [-3.38, 10.51] | 0.3581 |
| MedGemma-27B-text-it | E4 vs A3 | displayed_half_ulp | 46.49 | 71.49 | +25.00 | [13.71, 36.38] | 0.0001 |
| MedGemma-27B-text-it | E4 vs A3 | displayed_round_half_up | 46.49 | 71.49 | +25.00 | [13.71, 36.38] | 0.0001 |
| MedGemma-27B-text-it | E4 vs A3 | own_precision | 72.33 | 74.33 | +2.00 | [-5.98, 10.04] | 0.6414 |
| gpt-oss-120b | E4@8192 vs A3full | published_5pct | 97.55 | 96.75 | -0.80 | [-2.95, 1.15] | 0.4721 |
| gpt-oss-120b | E4@8192 vs A3full | displayed_half_ulp | 57.58 | 82.47 | +24.89 | [14.56, 35.55] | 0.0001 |
| gpt-oss-120b | E4@8192 vs A3full | displayed_round_half_up | 57.58 | 82.47 | +24.89 | [14.56, 35.55] | 0.0001 |
| gpt-oss-120b | E4@8192 vs A3full | own_precision | 92.95 | 85.38 | -7.56 | [-13.73, -2.20] | 0.0114 |
| gpt-oss-120b (same-stack A3) | E4@8192 vs A3full_rule | published_5pct | 97.04 | 96.75 | -0.29 | [-2.49, 1.98] | 0.8273 |
| gpt-oss-120b (same-stack A3) | E4@8192 vs A3full_rule | displayed_half_ulp | 57.40 | 82.47 | +25.07 | [14.78, 35.56] | 0.0001 |
| gpt-oss-120b (same-stack A3) | E4@8192 vs A3full_rule | displayed_round_half_up | 57.40 | 82.47 | +25.07 | [14.78, 35.56] | 0.0001 |
| gpt-oss-120b (same-stack A3) | E4@8192 vs A3full_rule | own_precision | 92.76 | 85.38 | -7.38 | [-13.91, -1.65] | 0.0224 |

Note on `gpt-oss-120b` under `own_precision`: E4 - A3 is -7.56 [-13.73, -2.20] (same-stack -7.38 [-13.91, -1.65]), the only interval excluding zero on the negative side. Because `own_precision` evaluates at `min(d_pred, d_gt)` and is lenient on coarser predictions, it favours A3's rounded prose over E4's full-precision floats (which also incur 4th-5th decimal losses on QTc, IBW, ABW, and Steroid Conversion that are consistent with intermediate rounding or different constants in the benchmark gold); read that negative gap as an upper bound for A3, not evidence that E4 is worse for `gpt-oss-120b`.

## Top decimal calculators shifting E4 - A3 under `displayed_half_ulp` (mean across 10 primary checkpoints)

Note: steep A3 drops here (for example `Body Mass Index (BMI)`, where A3 typically writes 1 decimal place while the benchmark gold stores 5) reflect precision-format mismatch rather than >5% arithmetic error; compare the `own_precision` gap shift alongside.

| Calculator | Mean A3 shift half-ULP (pp) | Mean E4 shift half-ULP (pp) | Mean gap shift half-ULP (pp) | Mean gap shift `own_precision` (pp) |
|---|---:|---:|---:|---:|
| Body Mass Index (BMI) | -97.30 | +0.00 | +97.30 | +46.80 |
| Target weight | -94.40 | -3.00 | +91.40 | +68.00 |
| HOMA-IR (Homeostatic Model Assessment for Insulin Resistance) | -96.70 | -9.50 | +87.20 | +18.70 |
| Body Surface Area Calculator | -86.80 | -0.30 | +86.50 | +25.70 |
| Fractional Excretion of Sodium (FENa) | -77.60 | -0.30 | +77.30 | +7.20 |
| Serum Osmolality | -88.40 | -14.70 | +73.70 | +20.10 |
| QTc Rautaharju Calculator | -76.80 | -4.90 | +71.90 | +46.80 |
| Delta Ratio | -57.40 | -0.50 | +56.90 | +5.90 |
| Mean Arterial Pressure (MAP) | -54.80 | +0.00 | +54.80 | +0.00 |
| Albumin Corrected Delta Ratio | -54.30 | -0.10 | +54.20 | +4.30 |

## Calculators with largest mean E4 shift under `displayed_half_ulp` (benchmark gold disagreement)

The large E4 losses on the five QTc calculators (`QTc Bazett Calculator`, `QTc Fridericia Calculator`, `QTc Framingham Calculator`, `QTc Hodges Calculator`, `QTc Rautaharju Calculator`), `Ideal Body Weight`, `Adjusted Body Weight`, and `Steroid Conversion Calculator` sit in the 4th-5th decimal and are consistent with intermediate rounding or different constants in the benchmark's gold computation; the replay does not identify which. E4 evaluates the supplied continuous formula directly in Python.

| Calculator | Mean E4 shift half-ULP (pp) | Mean E4 shift `own_precision` (pp) |
|---|---:|---:|
| QTc Fridericia Calculator | -88.80 | -88.30 |
| QTc Framingham Calculator | -83.90 | -36.20 |
| Ideal Body Weight | -76.40 | -70.30 |
| QTc Hodges Calculator | -72.90 | -0.80 |
| QTc Bazett Calculator | -69.00 | -67.00 |
| Adjusted Body Weight | -67.20 | -67.20 |
| Steroid Conversion Calculator | -62.50 | -54.70 |
| Creatinine Clearance (Cockcroft-Gault Equation) | -29.80 | -29.80 |
| CKD-EPI Equations for Glomerular Filtration Rate | -16.20 | -13.80 |
| Serum Osmolality | -14.70 | -11.80 |

Full tables: `precision_gaps.csv` and `per_calculator_deltas.csv`.
