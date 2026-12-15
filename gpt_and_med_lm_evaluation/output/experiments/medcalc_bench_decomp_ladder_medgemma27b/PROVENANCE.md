# Provenance backfill (#22)

This file supplements, and should be trusted over, the null `checkpoint_revision` and
`vllm_version` fields recorded in every `run_manifest_*.json` under this directory. The
manifests themselves are not edited; they remain the historical record of what each run
reported at the time. #226 (merged/mergeable, not yet landed when this campaign ran) fixes the
capture mechanism going forward, so future campaigns don't need a sidecar like this one.

**Model**: `google/medgemma-27b-text-it`, served via `vllm serve` with `TP=2` (no AWQ/quantized
checkpoint exists for this model, so it runs at full precision).

**Checkpoint revision**: `5b667cf2ddcf064085bc90952edb35a0edbfb79c`, resolved 2026-10-27 via
`HfApi().model_info('google/medgemma-27b-text-it').sha`. Caveat: this is the current main-branch
SHA as of the resolution date, not a SHA pinned at run time -- the campaign served the model
without `--revision`, so vLLM itself resolved `main` at serve time too, for both batches below.
This is provably the run-time SHA only if the gated HF repo was not updated between the run dates
and 2026-10-27; there is no stronger evidence available retroactively.

**vLLM version**: `0.26.0` for both batches. Verified by reading the `.venv-vllm` install record
directly rather than inferring it: `vllm`'s own dist-info has an install timestamp of 2026-07-27
14:50 EDT, unchanged (same `METADATA` mtime) when checked again on 2026-10-24 and again on
2026-10-27 -- no reinstall/upgrade happened in that venv across the whole campaign window, so the
same install served the 19 Oct run and the 23-24 Oct reruns.

**`git.dirty_worktree: true`**: the pinned campaign worktree
(`BODHI-Medcalc-worktrees/medgemma27b-ladder`) carried two kinds of uncommitted state at
manifest-write time: (a) the campaign's own output CSVs/manifests, accumulated and committed in
a batch afterward (same structural reason as #211/#212/#213, not a defect), and (b) the
`slurm/vllm_server_generic.slurm` edits committed in this PR (TP/`VLLM_EXTRA_ARGS` passthrough
reapplied from #208, and the `VLLM_WORKER_MULTIPROC_METHOD=spawn` requeue fix -- see "Reruns"
below for why that fix exists).

## Reruns (E4 seed42, E4 seed43, E1 seed46)

Ten of the fifteen committed result files are from the first server run, 19 Oct. The other three
-- E4 seed42, E4 seed43, E1 seed46 -- are from 23-24 Oct, after that work resumed.

**Why they were rerun**: at `TP=2`, the vLLM worker process intermittently hits a `CUDA unknown
error` during background-process init (a known fork-vs-multiprocessing issue), which SLURM's
`--requeue` then retries on a different node. The fix
(`VLLM_WORKER_MULTIPROC_METHOD=spawn`) was first passed as a submission-time env var, which
worked once but did not survive a later requeue (env vars set at `sbatch` submission are not
guaranteed to be reapplied when SLURM restarts a requeued job), so the bug recurred and crashed
the server mid-campaign while these three seed/arm tasks were still in flight. The fix now lives
hardcoded inside `slurm/vllm_server_generic.slurm` itself (this PR), so it survives any future
requeue regardless of how the job was originally submitted.

**Confirmed these are incomplete/crashed runs, not discarded complete ones**: the client script
(`slurm/qwencoder_ladder.slurm`) skips a seed outright if a `results_*.csv` for it already
exists -- it never overwrites a completed seed. Only one `results_*.csv` exists per seed/arm in
the final committed set; if the first attempt had completed, the rerun would have found that file
and skipped, producing two files or none from the rerun. The checkpoints for these three
seed/arm tasks were partial (progress in the low hundreds to high nine-hundreds of 1,100 rows,
observed live while this ran) when the server crashed, not 1,100/1,100 -- i.e. genuinely
incomplete attempts, not completed runs that were thrown away.

**Server flags and TP unchanged between batches**: both batches used the identical `vllm serve`
flags (`--max-model-len 8192 --gpu-memory-utilization 0.90 --tensor-parallel-size 2
--enforce-eager`) and the same vLLM install (`0.26.0`, confirmed above). The only difference
between the two batches is the presence/placement of the `VLLM_WORKER_MULTIPROC_METHOD=spawn`
fix, which is a requeue-reliability fix, not a serving-behavior change.
