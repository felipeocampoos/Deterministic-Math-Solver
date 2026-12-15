# Same-stack check of the placebo read-out (#42, #243)

Produced by `python analysis/placebo_samestack_check.py` on the 30 runs merged at `2eebc09`, under
`task/PLACEBO_SAMESTACK_CHECK.md`; the plan (`08d3e36`) and this script (`e7a61e5`) were committed
before any of these runs was read. Every run: 1,100 cases, seeds 42 to 46, runner `08d3e36`, vLLM
0.28.0, gold entities, 250-word note, one server per model for all three arms. Table:
`samestack_check.csv`. Intervals are calculator-cluster bootstrap 95% (10,000 draws, seed 0).

## Same-stack contrasts and recovery fraction

| Model | Contrast | Arm (%) | Reference (%) | Difference (pp) | 95% | Reading |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | `sibling_wrong - no_formula` | 28.05 | 29.09 | -1.04 | [-5.73, 3.38] | includes 0 |
| Qwen2.5-7B | `correct - no_formula` | 71.35 | 29.09 | +42.25 | [32.87, 51.75] | excludes 0 |
| Qwen2.5-7B | `correct - sibling_wrong` | 71.35 | 28.05 | +43.29 | [34.38, 52.18] | excludes 0 |
| Qwen2.5-7B | R for `sibling_wrong` | 28.05 | 29.09 | R = -0.025 | [-0.15, 0.08] | collapses |
| Mistral-7B-v0.3 | `sibling_wrong - no_formula` | 15.95 | 21.11 | -5.16 | [-9.00, -1.56] | excludes 0 |
| Mistral-7B-v0.3 | `correct - no_formula` | 38.82 | 21.11 | +17.71 | [11.27, 24.24] | excludes 0 |
| Mistral-7B-v0.3 | `correct - sibling_wrong` | 38.82 | 15.95 | +22.87 | [16.71, 29.29] | excludes 0 |
| Mistral-7B-v0.3 | R for `sibling_wrong` | 15.95 | 21.11 | R = -0.292 | [-0.67, -0.08] | collapses |

## Drift: each same-stack arm minus the committed run of that arm (paired on id and seed)

| Model | Arm | Same-stack (%) | Committed (%) | Difference (pp) | 95% | Reading |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | `no_formula` | 29.09 | 29.20 | -0.11 | [-0.96, 0.73] | includes 0 |
| Qwen2.5-7B | `correct` | 71.35 | 71.47 | -0.13 | [-1.02, 0.75] | includes 0 |
| Qwen2.5-7B | `sibling_wrong` | 28.05 | 27.13 | +0.93 | [-0.38, 2.24] | includes 0 |
| Mistral-7B-v0.3 | `no_formula` | 21.11 | 21.18 | -0.07 | [-1.13, 1.00] | includes 0 |
| Mistral-7B-v0.3 | `correct` | 38.82 | 39.09 | -0.27 | [-1.49, 0.93] | includes 0 |
| Mistral-7B-v0.3 | `sibling_wrong` | 15.95 | 16.35 | -0.40 | [-1.36, 0.55] | includes 0 |

## Reading, by the rules fixed in the plan

- The #243 verdict for `sibling_wrong`, "collapses", is confirmed on one stack for both models.
- Mistral `sibling_wrong - no_formula`: the same-stack interval excludes 0, so "a wrong formula is worse
  than none" holds for Mistral-7B on one stack. For Qwen2.5-7B there is no resolved difference.
- Drift: none of the six intervals excludes 0 (no resolved drift, not "no drift"); every point estimate
  is within 1 pp. The August `no_formula` baseline used by #243 is within about 1 pp of a same-stack
  rerun for both models, so reusing it did not move #243's conclusions.
- Scope: the committed placebo arms ran on vLLM 0.26.0 and these on 0.28.0, so the drift rows cross
  that stack change as well as run-to-run variation. Three contrasts and three drift checks per model,
  unadjusted, a robustness check and not a new confirmatory analysis.
