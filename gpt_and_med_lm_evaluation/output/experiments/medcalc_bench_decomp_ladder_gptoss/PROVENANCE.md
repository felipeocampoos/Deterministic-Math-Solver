# Provenance (#22 gap, same convention as the qwen72b / llama / medgemma sidecars)

Supplements the null `checkpoint_revision` / `vllm_version` fields and `git.dirty_worktree: true` in every
`run_manifest_*.json` here; the manifests are not edited.

**Model**: `openai/gpt-oss-120b`, served with `vllm serve` from the shared `.venv-vllm` on `mit_normal_gpu`.

**Runs**: 6 arms (A1, A2, A3, A3b, A5, AR) x 5 seeds (42-46), 1,100 cases each, run between 2026-08-27 and 2026-09-03 (file timestamps).
All 30 manifests record commit `76b63d7`. The server was preempted and restarted on several nodes
(manifests show base URLs on node4400:8003, node4500:8003, node4800:8004, node4801:8003, node5102:8003, node5200:8003, node5201:8003; node4801 served all five A5 runs and one A1 run), with
checkpoint/resume (#47) carrying the runs across restarts; every committed file is a complete 1,100-row run.

**Checkpoint revision**: `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`, resolved 2026-10-28 via
`HfApi().model_info('openai/gpt-oss-120b').sha`. The Hub commit history for the repo shows this as the last
commit (2025-08-26), before the earliest run (2026-08-27) and with no later commit, so it is the revision the
runs read, not only today's main.

**Dataset revision**: the runs read `nsk7153/MedCalc-Bench-Verified` at `5488179` (the repo's
`DEFAULT_DATASET_REVISION`); `dataset.checkpoint_revision` is null in all 30 manifests. Gold answers, both limits
and the note prefix of all 1,100 ids match that revision. HF main moved on 2026-09-05/08, after these runs.

**vLLM version**: `0.26.0`. The shared `.venv-vllm` dist-info (`vllm-0.26.0.dist-info/METADATA`) has mtime
2026-07-27, before the earliest run (2026-08-27) and unchanged since, so no reinstall happened in the run window. This infers the
server's version from that venv; the manifests themselves do not record it.

**`git.dirty_worktree: true`**: structural, as on the other families (the worktree held its own uncommitted
output tree at manifest-write time).

**Comparison arms**: the gpt-4.1-nano ladder (`../medcalc_bench_ladder`) has the same six arms, 5 seeds each.
Per-arm manifests agree on `max_case_words=250`, `max_tokens=4096`, `entity_mode` and `suppress_formula` for every
arm. They do NOT agree on `tool_extraction_max_tokens` for the arms that extract variables (A5 and AR): **4096 for
gpt-oss-120b, 512 for gpt-4.1-nano** (and for every other family with an A5 arm). A reasoning model needs the larger
budget; it touches the cross-model A5 - A1 and AR - A3 / AR - A1 comparisons. gpt-oss A5 has 36 `extraction_invalid`
rows on supported calculators, nano has none.
In the nano manifests only 1 of 5 seeds each of A1, A2 and A3b carries a commit (`0d618e7`); A3, A5 and AR carry none.
`0d618e7..76b63d7` is one README-only commit (#68), so the runner code is the same as for the gpt-oss runs.

**Formula catalogue (#234, #241)**: the six ladder arms above ran at `76b63d7`, before the catalogue audit of 5 and 6 Sep:
fingerprint `89408a8559ad`, 77 formula texts. The audited catalogue (fingerprint `44da838a4e51`, 83 texts) changed the
text of 33 of the 55 calculators. The ladder A3 shows the formula, so it is a pre-audit run and must not be paired with
E4, E1 or the whole-note A3 (all on the audited catalogue; `E4` and `E1` in this directory were added by #234 and ran at
`5777f61`). A3b shows no formula and is unaffected. `analysis/gptoss_programsolve_gaps.py` flags every pair with this A3
as `cross_catalogue`.

**Not committed**: per-seed `checkpoint_*.jsonl` / `.lock` files (resume scratch, 140 MB).
