# Counterfactual single-variable edits (#41): read-out

Produced by `python analysis/counterfactual_readout.py` on the 60 runs merged at `9c680b7`, under
`task/COUNTERFACTUAL_PREREGISTRATION.md` with Amendments 1 (`a1ee010`) and 2 (`238ac38`), both
committed before this read-out. Full output: `readout.json`, `per_calculator_stale.csv`. Every run:
605 cases, seeds 42 to 46, runner `3503183`, vLLM 0.28.0. Rates are over (case, seed) pairs correct on
the original variant; intervals are calculator-cluster bootstrap (10,000 draws, seed 0).

## Order of reading and the control (A1.3)

A1.3 says the A1 outside-window control is read first and a value well below 100% stops the read-out
until explained. The read-out script printed the control and the primary contrast in one pass, so
the primary result was seen before the control was explained. The control was then investigated and
the read-out continued:

| Model | Stale pairs / original-correct pairs (cases) | Rate | 95% |
|---|---|---|---|
| Qwen2.5-7B | 35 / 48 (33) | 72.92% | [56.25, 86.79] |
| Mistral-7B-v0.3 | 33 / 65 (44) | 50.77% | [32.84, 67.47] |

Explanation (post hoc): the pipeline sends identical prompts outside the window (`primary_prompt_hash`
equal in 1,350 of 1,350 pairs per model) and different prompts inside it (equal in 0). With an
identical prompt the two runs return byte-identical text in 32.4% (Qwen2.5) and 31.7% (Mistral) of
pairs, and the same correctness in 94.7% and 94.2%. Generation is not reproducible run to run, so the
control measures how often a correct answer is reproduced at all, not 100%. Amendment 1's premise was
wrong; the pipeline is not. Read the in-window rates below against these ceilings.

## Primary (A1.2): Qwen2.5 minus Mistral, A1, edit inside the first 120 words

| Model | Stale pairs / denominator pairs | Distinct cases (stale / denominator) | Calculators | Rate | 95% |
|---|---|---|---|---|---|
| Qwen2.5-7B | 23 / 622 | 18 / 175 | 28 | 3.70% | [1.44, 8.66] |
| Mistral-7B-v0.3 | 29 / 341 | 23 / 140 | 29 | 8.50% | [3.78, 16.00] |

Difference −4.81 pp, 95% [−11.08, 0.48]: **no resolved difference in stale-answer rate.** The point
estimate runs against the memorisation direction (the post-release model returns the pre-edit answer
less often). A null is an upper bound, not "no contamination": the design cannot exclude Qwen2.5
being up to 0.48 pp above Mistral, and A1.5 states the power limits. Both rates sit far below the
reproduction ceilings above.

## Secondary (A1.4): does the model recompute from supplied inputs? One-sided 98.75% bound below 5%

| Model / arm | Stale pairs / denominator (cases) | Rate | 95% | Upper bound | Verdict |
|---|---|---|---|---|---|
| Qwen2.5 A3 | 35 / 2,247 (14 / 473) | 1.56% | [0.24, 3.86] | 4.32% | recomputes from supplied inputs |
| Qwen2.5 E4 | 19 / 2,447 (10 / 514) | 0.78% | [0.04, 1.88] | 2.09% | recomputes from supplied inputs |
| Mistral A3 | 67 / 1,219 (25 / 290) | 5.50% | [2.71, 9.42] | 10.24% | bound not below 5% |
| Mistral E4 | 8 / 1,038 (2 / 259) | 0.77% | [0.00, 1.93] | 2.15% | recomputes from supplied inputs |

## Accuracy drop, original minus edited (Holm over six)

| Model / arm | Original | Edited | Drop (pp) | Case 95% | Cluster 95% | p | Holm p |
|---|---|---|---|---|---|---|---|
| Qwen2.5 A1 | 22.15 | 21.02 | 1.12 | [−0.23, 2.51] | [−0.35, 2.70] | 0.131 | 0.262 |
| Qwen2.5 A3 | 74.28 | 68.17 | 6.12 | [3.50, 8.83] | [1.87, 11.11] | 0.0001 | 0.0006 |
| Qwen2.5 E4 | 80.89 | 78.91 | 1.98 | [0.20, 3.87] | [0.41, 3.65] | 0.0403 | 0.1209 |
| Mistral A1 | 13.42 | 11.17 | 2.25 | [0.69, 3.77] | [0.78, 3.87] | 0.004 | 0.02 |
| Mistral A3 | 40.30 | 39.27 | 1.02 | [−2.38, 4.36] | [−3.00, 5.37] | 0.5646 | 0.5646 |
| Mistral E4 | 34.31 | 30.88 | 3.44 | [0.33, 6.48] | [−0.59, 7.26] | 0.0256 | 0.1024 |

A drop is not a stale answer: the x1.30 edits move values toward the clinical extremes (A1.7, S3), so
edited cases can be harder. Only Qwen2.5 A3 and Mistral A1 survive Holm.

## Exploratory (labelled, unadjusted): `readout.json`, key `exploratory`

- Output type: stale rates are low on decimal outputs (A1: Qwen2.5 1.40%, Mistral 6.56%; E4: 0.00%
  and 0.51%) and higher on integer and date outputs (A1: 28.85% and 25.00%; A3: 14.29% and 33.04%).
  Post hoc: the integer cases are mostly one-point score changes where the edit crosses a threshold
  (Child-Pugh INR bands give 20 of the 35 Qwen2.5 A3 stale pairs), where answering the old score is
  equally consistent with misapplying the threshold, so this stratum does not separate recall from
  rule errors.
- Sensitivity sets S1, S2, S3 (rates only; the between-model difference is not recomputed, and the
  exploratory bounds are 97.5%): A1 inside the window stays lower for Qwen2.5 than for Mistral in all
  three (2.98 against 7.03%, 2.94 against 6.75%, 2.45 against 6.54%); Mistral A3 stays above 5% at its
  upper bound (9.02, 9.37, 9.53%), and the other three A3/E4 bounds stay below it.
- Per-calculator rates: `per_calculator_stale.csv`, calculators with at least 10 edited cases.

## What this supports

On these 605 edited cases neither 7B model shows an excess of pre-edit answers that would point to
recall of MedCalc-Bench note-answer pairs, and the post-release model is not more stale than the
pre-release anchor. When the formula and the edited inputs are supplied, Program-Solve (E4)
recomputes in both models (bounds near 2%), and Open-book arithmetic (A3) does for Qwen2.5 but not
demonstrably for Mistral. Limits: one anchor model, release date as the only contamination proxy, the
power limits in A1.5, and run-to-run variability that caps reproduction of even unedited answers.

## Amendment 3: Qwen2-7B, a pre-release anchor from the same family (added 14 Nov)

Registered in Amendment 3 (commit f0cbb46) after the read-out above was known and before any Qwen2 run.
This contrast is secondary and was added after the primary result; the primary result and its wording
stand. Output: `readout_qwen2.json` (`analysis/counterfactual_readout.py --same-family`).

Pipeline checks before reading: 30 result files of 605 rows; seeds 42 to 46 in every arm and variant;
all 30 manifests record 9c680b7 (3503183 plus result files, no code difference); the server log shows
vLLM 0.28.0 loading snapshot `f2826a00ceef68f0f2b946d945ecc0477ce4450c`; outside the window the A1
prompt hashes of the two variants are equal in 1,350 of 1,350 pairs and inside it in 0 of 1,675.

Control, A1 with the edit outside the 120 words (listed first, no stop rule, A3.6):

| Model | Stale pairs / original-correct pairs (cases) | Rate | 95% |
|---|---|---|---|
| Qwen2.5-7B | 35 / 48 (33) | 72.92% | [56.25, 86.79] |
| Qwen2-7B | 20 / 26 (15) | 76.92% | [64.00, 88.24] |

Added contrast (A3.4), A1 with the edit inside the first 120 words:

| Model | Stale pairs / original-correct pairs | Stale cases / cases | Rate | 95% |
|---|---|---|---|---|
| Qwen2.5-7B (post-release) | 23 / 622 | 18 / 175 | 3.70% | [1.44, 8.66] |
| Qwen2-7B (pre-release) | 22 / 318 | 15 / 117 | 6.92% | [2.43, 16.42] |

Qwen2.5 minus Qwen2: **-3.22 pp, 95% [-10.01, 0.75], 97.5% [-11.48, 1.26]** (joint calculator
bootstrap, 10,000 draws). Verdict under A3.4: **no resolved difference in stale-answer rate**. The point estimate again has
the sign opposite to the one memorisation predicts: the model released after the benchmark returns the
pre-edit answer less often than its predecessor. Qwen2 answers far fewer original cases correctly from
the note alone, so its denominator is 318 pairs against 622 and its interval is wider; no
power claim was registered (A3.7).

A3 and E4 (A3.5), stale rate over pairs correct before the edit:

| Arm | Stale / correct pairs (cases) | Rate | 95% | Upper, 98.75% | Upper, 99.17% | Recomputes (99.17% bound below 5%) |
|---|---|---|---|---|---|---|
| A3 | 24 / 1865 (12 / 407) | 1.29% | [0.26, 2.72] | 3.01% | 3.15% | yes |
| E4 | 10 / 1865 (7 / 420) | 0.54% | [0.11, 1.19] | 1.31% | 1.36% | yes |

Accuracy, original minus edited, Holm within the three Qwen2 arms:

| Arm | Original | Edited | Difference (pp) | Cluster 95% | Permutation p | Holm p |
|---|---|---|---|---|---|---|
| A1 | 11.37 | 10.51 | +0.86 | [-0.62, 2.27] | 0.1586 | 0.1959 |
| A3 | 61.65 | 59.31 | +2.35 | [-1.22, 6.28] | 0.0718 | 0.1959 |
| E4 | 61.65 | 59.54 | +2.12 | [-0.37, 5.03] | 0.0653 | 0.1959 |

Exploratory: by output type the A1 stale rate is 2.18% (6 / 275) for decimals and 37.21%
(16 / 43) for integers and dates, the pattern seen for the other two models. The sensitivity sets
S1 to S3 give 5.50%, 5.90% and 3.55%.

What this adds and what it does not. With an anchor from the same family the between-family
difference is gone from the comparison and the result is the same: no resolved difference, with the
sign against recall. Capability still differs (Qwen2 is correct on about half as many note-only
pairs), the two models were released three months apart and may share pre-benchmark training data,
and three 7B checkpoints cannot separate release date from training recipe.
