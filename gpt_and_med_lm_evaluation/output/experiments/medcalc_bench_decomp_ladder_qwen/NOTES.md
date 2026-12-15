# Qwen2.5-7B-Instruct decomposition ladder (#69) — provenance notes

## A4 is carried over from #54, not measured on Qwen

There is no `A4/` directory in this tree. A4 (gold entities + deterministic
solver) makes zero LLM calls, so it is model-independent by construction —
the same 440/440 result applies to every model. It is measured once, on the
nano branch (`results/nano-ladder-54`, `output/experiments/medcalc_bench_ladder/A4/gold_solver_audit.csv`),
and reused here rather than re-run.

## `dirty_worktree: true` on every manifest in this tree

Every run manifest in this ladder records `git.dirty_worktree: true` at
commit `0d618e7` ("fix: keep A5 extraction on the full patient note", #75).
This is **not** an uncommitted code change: `get_git_context()`
(`refinement/run_manifest.py:41-51`) computes this from `git status
--porcelain`, which flags *any* untracked file, not just modified tracked
ones. Every worktree used for this project's runs carries an untracked
`.venv312` symlink and a copied `.env` (neither committed, both required to
run) — confirmed by reproducing the identical `?? gpt_and_med_lm_evaluation/.venv312`
output in a fresh worktree checked out at the same commit, with no other
changes present. The code that ran is exactly `0d618e7`; no diff exists.
