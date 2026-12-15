# gpt-oss-120b outside the test set, and two test-set arms that were missing

Run on 14 Nov 2026 on MIT ORCD. Five seeds (42 to 46) per arm. Read-outs: `analysis/testb_gaps.py`, `analysis/external_dataset_gaps.py`, `analysis/repair_recovery.py`, `analysis/gptoss_e4_cap_rerun.py`, and `analysis/gptoss_external_summary.py` for the table and the bound below. Intervals are 95% calculator-cluster bootstrap intervals; gaps are percentage points.

## Program-Solve and Blind Program-Solve minus Open-book arithmetic

| Set | Cases / calculators | Open-book | Program-Solve | Gap | 95% CI | Blind | Gap | 95% CI |
|---|---|---|---|---|---|---|---|---|
| MedCalc-Bench test set | 1100 / 55 | 97.55 | 96.75 | -0.80 | [-2.95, 1.15] | 70.93 | -26.62 | [-35.53, -18.44] |
| Test-B | 1096 / 55 | 91.11 | 92.57 | +1.46 | [-0.80, 4.03] | 63.05 | -28.07 | [-36.22, -20.42] |
| CMedCalc-Bench | 783 / 52 | 86.28 | 85.29 | -1.00 | [-3.05, 0.67] | 60.92 | -25.36 | [-33.66, -17.95] |
| MIMIC-IV v1 | 226 / 12 | 85.75 | 83.01 | -2.74 | [-7.17, 1.96] | 31.95 | -53.81 | [-68.11, -38.30] |
| MIMIC-IV v2 | 259 / 13 | 89.27 | 90.89 | +1.62 | [-2.09, 6.31] | 26.49 | -62.78 | [-76.90, -46.23] |
| MIMIC-IV v1 and v2 | 485 / 25 | 87.63 | 87.22 | -0.41 | [-3.57, 2.97] | 29.03 | -58.60 | [-69.28, -46.91] |

The test-set row is the matched contrast of #238 (whole-note Open-book arm, program arms at 8,192 program tokens), read from the `test_` columns of `testb/testb_gaps.csv`. The MIMIC-IV rows are computed on the cluster against the full results and copied to `mimic_gaps.csv`; the redacted per-case files are on `exp/gptoss-mimic`.

No Program-Solve minus Open-book interval excludes zero on any set. Blind Program-Solve is below Open-book arithmetic on every set.

## Repair arm (test set)

E4R against E4 at 8,192 program tokens (#238): no-value rate 0.76% to 0.00%; the repair turn fired on 44 of 5500 rows, 44 got a value and 44 are correct. Accuracy 96.75 to 97.73, +0.98 [-0.15, 2.47]. E4R minus whole-note Open-book arithmetic: +0.18 [-1.20, 1.67].

## 250-word Open-book arm on the current catalogue (test set)

The August 250-word Open-book arm used the older formula catalogue, so its contrasts with later arms crossed catalogues. Rerun on the current catalogue: accuracy 97.24. Whole note minus 250 words: +0.31 [-0.31, 1.07]. Program-Solve minus the 250-word arm: -0.49 [-2.65, 1.71].

## Empty responses

gpt-oss sometimes returns no final answer because its reasoning uses the whole 4,096-token budget. The runner retries twice; when all three responses are empty it records an empty prediction, scored as wrong (commit 8e66388, `tests/test_call_model_empty_content.py`). Before that commit it raised, and one Test-B Open-book case failed six times in a row, so resuming could not finish the task. Counts from the client logs are in `empty_content_counts.csv`:

- Test-B Open-book arithmetic: 72 calls empty on the first attempt, 46 empty predictions in 5480 rows.
- Test-set 250-word Open-book arm: 42 and 15 in 5500 rows.
- Every other task (CMedCalc-Bench and MIMIC-IV Open-book arms, all Program-Solve, Blind and repair tasks): 0 empty responses.
- Tracebacks in the logs of the committed runs: 0.

The test-set whole-note Open-book arm (#234) ran before this rule and has 0 empty rows in 5500, so it and the new Open-book arms were not produced under the same rule. `empty_content_bound.csv` gives each affected contrast with every empty Open-book row counted as correct, the most the rule can have cost Open-book arithmetic:

- Test-B, Program-Solve minus Open-book: +1.46 becomes +0.62 [-1.15, 2.47]; Blind minus Open-book: -28.07 becomes -28.91 [-37.43, -21.04].
- Test set, whole note minus 250 words: +0.31 becomes +0.04 [-0.38, 0.47]; Program-Solve minus the 250-word arm: -0.49 becomes -0.76 [-2.78, 1.29].

No conclusion changes under the bound.

## Provenance

- Model `openai/gpt-oss-120b`, snapshot `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`, served with vLLM 0.28.0 (`--max-model-len 16384`), one GPU per server on `mit_preemptable`; one server was preempted once and its clients resumed from their checkpoints.
- Client: commit `6af6545` (the cluster's integration branch; same formula catalogue as #238, checked by diff) plus the empty-content rule above. All 70 manifests record `6af6545` (read on the cluster); the 40 committed here also record a dirty worktree (the rule and untracked outputs) and vLLM 0.28.0. The MIMIC-IV manifests are not committed.
- Flags. Open-book arms: the nine checkpoints' flags (`--max-tokens 4096`; whole note on Test-B, CMedCalc-Bench and MIMIC-IV; 250 words for the test-set rerun). Program-Solve, Blind and repair arms: 8,192 program tokens, `--max-tokens 4096`, 4,096 extraction tokens, as in #238. The nine open-weight checkpoints used 2,048 (Program-Solve) and 1,024 (Blind) program tokens.
- The Open-book tasks of Test-B and the 250-word rerun were restarted from scratch after the rule was added, so every committed row follows it. The program tasks started before the rule and never met an empty response.
- Row counts: 1,096 (Test-B), 1,100 (test set), 783 (CMedCalc-Bench), 226 and 259 (MIMIC-IV v1 and v2) per seed, five seeds each, checked on the cluster before copying.
- Not committed: checkpoint and lock files; MIMIC-IV per-case text (the redacted files on `exp/gptoss-mimic` keep scoring and configuration columns with hashed ids).

## Check: the whole-note Open-book arm rerun under the empty-response rule (16 Nov)

The whole-note Open-book arm of #234 (commit 5777f61, vLLM 0.26.0) ran before the rule: 13 of its client tasks stopped after three empty responses and were resubmitted until the model answered (provenance in #234's `RESULTS.md`), so it has no empty row. It stays the comparator in every read-out. As a check, the arm was rerun with the same flags (whole note, `--max-tokens 4096`, 512 extraction tokens, five seeds) under the rule on vLLM 0.28.0, the serving stack of the 8,192-token program arms, into `medcalc_bench_decomp_ladder_gptoss_a3_fullnote_rule` (all five manifests: commit 6af6545, vLLM 0.28.0). From `gptoss_programsolve/e4_p8192_gaps.csv` and `e4_p8192_arms.csv`:

- Accuracy 97.04 against 97.55; rerun minus the #234 arm -0.51 [-1.16, 0.04] (case-level [-0.98, -0.05]). The difference combines the rule and the serving stack; 10 of the 5,500 rerun rows are empty predictions (`empty_content_counts.csv`).
- Program-Solve minus Open-book: -0.29 [-2.49, 1.98] against the rerun, -0.80 [-2.95, 1.15] against the #234 arm.
- Blind Program-Solve minus Open-book against the rerun: -26.11 [-34.96, -18.04].
- Whole note minus 250 words, both under the rule: -0.20 [-0.69, 0.27].

No conclusion changes. The runner of the run commit 6af6545 differs from 8e66388 only by the empty-response rule (ten lines of `run_medcalc_bench_free_text.py`, checked by Felipe in the review of #257).
