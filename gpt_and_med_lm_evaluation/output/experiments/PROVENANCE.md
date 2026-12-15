# Provenance: which record is authoritative, and which run dirs are canonical

## The per-case CSV is authoritative; the run manifest is not (for older runs)

Each run writes two things next to each other:

- `results_<ts>_s<seed>.csv` — one row per case, carrying the **resolved** columns
  `entity_mode`, `program_open_book`, `open_book`, `formula_present`, `suppress_formula`,
  `required_variable_names`, etc. **These columns are the authoritative record of what the run did.**
- `run_manifest_<ts>_s<seed>.json` — a `config` block.

On runs produced before ~2026-09 the manifest `config` block is **unreliable**:

- it recorded `entity_mode` from the CLI default rather than the per-row resolution, so a
  Program-Solve run that was given gold variables could show `entity_mode: "none"`; and
- it did not record `program_open_book` at all.

`--program-open-book` supplies **both** the formula text and the gold variables (independent of
`--entity-mode`), so a manifest that omits it cannot tell you whether an arm was variable-blind. This
is exactly what mis-led the first pass of issue #163: the manifest said `entity_mode=none` for
`medcalc_bench_decomp_ladder_qwen/E4`, while the CSV for the same `run_id` correctly said
`entity_mode=gold, program_open_book=True, formula_present=True`. The arms were matched all along.

**Rule: to decide what an arm did, read the CSV columns, not the manifest `config` block.** The
manifest writer now also records `program_open_book` / `program_formula_given` /
`program_entities_given` (run_medcalc_bench_free_text.py), so manifests written from this commit
forward are trustworthy; existing on-disk manifests are left as-is and are superseded by the CSV.

## Canonical run directories for the headline arms

The Program-Solve vs Open-book comparison and the full ladder read:

```
output/experiments/medcalc_bench_decomp_ladder_{qwen,qwen32b,mistral,phi35}/{A3,E4,E5,E1,E1F,E1E,...}
```

The Qwen 7B / 32B `A3`/`E4`/`E5` data is the **"final rerun under corrected formula catalogue"**
(commits `0bd8a85` for 7B, `507ac14` for 32B), with the program token cap at 2048. These give, on the
full 1,100, Program-Solve 75.31 / 90.53 against Open-book 72.02 / 83.47 (gaps +3.29 / +7.05), and are
the numbers `paper_paired_stats.csv` and the generated `supplement_tables.tex` in this directory
report. The paper snapshot under `Medcalc/GlobalSouthAI/` is an untracked copy frozen at the
2026-09-05 workshop submission (pre-rerun: 58.11 / 71.44), and is not regenerated from this data.

Quarantined siblings (`*/quarantine/*`) and `*.pre_datefix_backup.csv` files are never data; both
loaders already skip them.

## The loaders now verify the arm against its own record

`analysis/paper_paired_stats.py::load` and `analysis/build_supplement_tables.py::cell` call
`formulate_failure_buckets.assert_arm_config(df, arm, source=...)` after reading the CSVs. It checks
the resolved columns against `ARM_EXPECTED_CONFIG` (the per-arm definition) and raises if a run dir
labeled, say, `E4` does not actually carry `program_open_book=True, entity_mode=gold,
formula_present=True`. A column absent from an older CSV is skipped, so the guard fires only on a
present-but-wrong value. If you add an arm, add its invariant to `ARM_EXPECTED_CONFIG`.
