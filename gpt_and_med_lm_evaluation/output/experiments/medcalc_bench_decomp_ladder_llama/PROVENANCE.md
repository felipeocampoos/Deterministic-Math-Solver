# Provenance backfill (#22)

This file supplements, and should be trusted over, the null `checkpoint_revision` and
`vllm_version` fields recorded in every `run_manifest_*.json` under this directory. The
manifests themselves are not edited; they remain the historical record of what each run
reported at the time. A forward fix (slurm-published sidecars, consumed via
`OPENAI_COMPATIBLE_VLLM_VERSION`/`OPENAI_COMPATIBLE_MODEL_REVISION` in `run_manifest.py`, #226)
closes this gap for all campaigns from here on; this campaign predates that fix.

**Model**: `meta-llama/Llama-3.1-8B-Instruct`, served via `vllm serve`, single GPU.

**Checkpoint revision**: `0e9e39f249a16976918f6564b8830bc894c89659`, resolved 2026-10-24 via
`HfApi().model_info('meta-llama/Llama-3.1-8B-Instruct').sha`. Caveat: this is the current
main-branch SHA as of the resolution date, not a SHA pinned at run time -- the campaign served
the model without `--revision`, so vLLM itself resolved `main` at serve time too. This is
provably the run-time SHA only if the gated HF repo was not updated between the run date and
2026-10-24; there is no stronger evidence available retroactively.

**vLLM version**: `0.26.0`, read today via `importlib.metadata.version('vllm')` in the shared
`.venv-vllm` (the same probe `run_manifest.py`'s `_probe_environment()` uses). Supporting
evidence this was also the version at run time, not just today: `vllm`'s own dist-info in
`.venv-vllm` has an install timestamp of 2026-07-27, well before this campaign ran, with no
later reinstall/upgrade found in that venv.

**`git.dirty_worktree: true`**: expected and structural (#22), not addressed here. This
campaign's pinned worktree (`BODHI-Medcalc-worktrees/llama31-8b`) accumulated its own output
CSVs/manifests as untracked files during the run, committed in a batch afterward -- not a
reproducibility defect.
