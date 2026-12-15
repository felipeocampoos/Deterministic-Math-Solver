# Provenance backfill (#22)

This file supplements, and should be trusted over, the null `checkpoint_revision` and
`vllm_version` fields recorded in every `run_manifest_*.json` under this directory. The
manifests themselves are not edited; they remain the historical record of what each run
reported at the time. A forward fix (slurm-published sidecars, consumed via
`OPENAI_COMPATIBLE_VLLM_VERSION`/`OPENAI_COMPATIBLE_MODEL_REVISION` in `run_manifest.py`, #226)
closes this gap for all campaigns from here on; this campaign predates that fix.

**Model**: `google/medgemma-4b-it`, served via `vllm serve`, single GPU, text-only (no
multimodal flags -- this pipeline never constructs image content).

**Checkpoint revision**: `290cda5eeccbee130f987c4ad74a59ae6f196408`, resolved 2026-10-24 via
`HfApi().model_info('google/medgemma-4b-it').sha`. Caveat: this is the current main-branch SHA
as of the resolution date, not a SHA pinned at run time -- the campaign served the model
without `--revision`, so vLLM itself resolved `main` at serve time too. This is provably the
run-time SHA only if the gated HF repo was not updated between the run date and 2026-10-24;
there is no stronger evidence available retroactively.

**vLLM version**: `0.26.0`, read today via `importlib.metadata.version('vllm')` in the shared
`.venv-vllm` (the same probe `run_manifest.py`'s `_probe_environment()` uses). Supporting
evidence this was also the version at run time, not just today: `vllm`'s own dist-info in
`.venv-vllm` has an install timestamp of 2026-07-27, well before this campaign ran, with no
later reinstall/upgrade found in that venv.

**`git.dirty_worktree: true`**: expected and structural (#22), not addressed here. This
campaign's pinned worktree (`BODHI-Medcalc-worktrees/medgemma4b`) accumulated its own output
CSVs/manifests as untracked files during the run, committed in a batch afterward -- not a
reproducibility defect.

**Separately flagged, not resolved here**: maximinl's review also noted the client-side
`transformers==4.41.2` version recorded in these manifests looks stale/mismatched, and that
the branch's manifests record commit `7235f42` while `merge-base` with `main` is `1355a89`.
Both remain open observations on the PR thread -- this sidecar does not reconcile them.
