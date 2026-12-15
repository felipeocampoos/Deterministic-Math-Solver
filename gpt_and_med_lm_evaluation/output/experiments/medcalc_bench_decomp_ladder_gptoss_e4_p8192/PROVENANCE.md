# Provenance: gpt-oss-120b E4 at 8,192 program tokens (#234)

**What changed against the committed E4** (`../medcalc_bench_decomp_ladder_gptoss/E4`): the flag
`--tool-program-max-tokens`, 2048 to 8192, and the serving stack below. Same
`slurm/qwencoder_ladder.slurm` group 1 flags (`--program-open-book`, gold entities, `--max-case-words 250` passed but not
applied by the program arms, which read the whole note via `tool_extraction_max_case_words` 0,
`--max-tokens 4096`, `--tool-extraction-max-tokens 4096` via `COMMON_ARGS`), seeds 42 to 46, 1,100
cases each.

**Runner commit.** The rerun ran at `8962a22` (the head of #234); the committed E4 manifests record
`5777f61`, now on GitHub (branch `results/gptoss120b-programsolve-56`, pushed 10 Nov for #241). The
diff of the runner files between the two commits (`run_medcalc_bench_free_text.py`,
`calculator_formulas.py`, `prepare_hf_medcalc_bench.py`; `tool_calculators.py` unchanged) adds only the
extra-formulas hook, which returns nothing when `EXTRA_CALCULATOR_FORMULAS_PATH` is unset, and the
local-dataset output root and provenance, which are no-ops for the Hub dataset these runs use. The
formula catalogue fingerprint (`analysis/comparability.py`, #242) is the same at both commits,
`44da838a4e51` (83 texts). Both manifests record `git.dirty_worktree: true`.

**Why.** 267 of the 270 blank E4 rows at 2048 end with `finish_reason=length`, concentrated in the
long post-audit score formulas. E1 at 4096 still truncated 58 of 100 APACHE II programs, so 4096 was
not enough; 8192 needs `--max-model-len 16384` on the server.

**Serving stack.** `openai/gpt-oss-120b`, `slurm/vllm_server.slurm` in the `medcalc-vllm`
environment, one H100 80 GB on `mit_preemptable` with requeue, `--max-model-len 16384`, port 8234.
Against the committed E4 manifests the whole stack differs:

| Component | Committed E4 | This rerun |
|---|---|---|
| vLLM | 0.26.0 | 0.28.0 |
| torch | 2.11.0 | 2.13.0 |
| transformers | 4.41.2 | 5.16.1 |
| openai client | 2.20.0 | 3.6.0 |
| Python | 3.12.3 | 3.12.14 |

The server was preempted once and requeued before the clients started; the clients ran as
`srun --overlap` steps inside the server job, and every committed file is a complete 1,100-row run.

**Model revision.** The new manifests leave `dataset.checkpoint_revision` null (the runner was not
given it); the committed E4 records `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`. The server job log
does not print it either. The revision is taken from the shared ORCD HF cache, which holds exactly one
gpt-oss-120b snapshot, `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`, with `refs/main` pointing to it.
Future runs should pass the revision to the runner so the manifest records it.

**Stack calibration.** `../medcalc_bench_decomp_ladder_gptoss_e4_p2048_vllm028/E4` repeats E4 at
2048, seed 42 only, on the same server, so the stack change can be sized against the committed
seed-42 file (`gptoss_programsolve/e4_p8192_gaps.csv`, last row). It measures the whole stack
together, not vLLM alone.

**How to read the headline.** E4@8192 minus whole-note A3 is −0.80 pp, calculator-cluster 95%
[−2.95, 1.15], permutation p 0.09: no resolved difference. It is not evidence of parity (no
equivalence margin was set), and the stack calibration (−0.82 [−1.82, 0.09], one seed) is the same
size, so the stack could account for all of it. E4@8192 minus E4@2048 is +3.73 pp, case-level
[2.65, 4.89], calculator-cluster [0.16, 8.67]: real, but the cluster lower bound near 0 shows the gain
comes from a few calculators.

**Blind arm at the same budget (added 11 Nov).** `../medcalc_bench_decomp_ladder_gptoss_e1_p8192/E1`
repeats Blind Program-Solve (E1) with `--tool-program-max-tokens 8192` (the committed E1 ran at 4096),
every other flag as in the committed E1 manifests (note only, whole note as for every program arm, `--max-case-words 250` passed but not applied, `--max-tokens 4096`,
`--tool-extraction-max-tokens 4096`), seeds 42 to 46, 1,100 cases each, same serving stack and server
settings as E4@8192. Its manifests record `2b01ced`, which is `8962a22` plus the E4@8192 result files
(no code change). The contrasts were added to `analysis/gptoss_e4_cap_rerun.py` before the runs
finished. Read-out (`gptoss_programsolve/e4_p8192_gaps.csv`): E1@8192 minus E4@8192 is −25.82 pp,
calculator-cluster 95% [−34.42, −17.93], against −26.24 [−34.89, −18.35] with E1 at 4096; E1@8192
minus E1@4096 is +0.42 pp [−0.38, 1.22], no resolved difference (this contrast also crosses the
serving stack). The 58 `length` finishes of E1 at 4096, all APACHE II, fall to 0 and APACHE II moves
from 6% to 11%: the programs now finish and are mostly wrong. The blind gap is therefore not a cap
effect.

**Not committed.** Per-seed checkpoint files (resume scratch) and client logs.
