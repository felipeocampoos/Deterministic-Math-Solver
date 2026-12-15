# Towards a Deterministic Math Solver for Clinical Language Models

Code, derived results and clinician reviews behind the paper. The paper compares letting a language model do
the arithmetic of a clinical calculator itself with having it write a short program that a sandbox runs
(Program-Solve). The comparison covers MedCalc-Bench-Verified, two external sets (CMedCalc-Bench and a
MIMIC-IV extension) and nine open-weight checkpoints.

This repository is a cleaned snapshot of the working repository. It holds only the code and results the paper
uses.

## Layout

```
gpt_and_med_lm_evaluation/
  run_medcalc_bench_free_text.py   the runner: every arm, every model, one entry point
  prepare_hf_medcalc_bench.py      downloads MedCalc-Bench-Verified from Hugging Face
  program_sandbox.py               executes model-written programs (Program-Solve)
  tool_calculators.py              the calculator library (Extract-Solve, Gold-Solve)
  calculator_formulas.py           the formula pages given to the formula-given arms
  adapters/                        CMedCalc-Bench, counterfactual (v1.3.0 edits), MIMIC-IV v1 and v2
  refinement/                      run manifests, metrics, statistics helpers
  analysis/                        one script per table, figure or audit (see below)
  annotation/                      clinician review sheets, as returned, and their keys
  datasets/                        dataset metadata and the Test-B ids (no case text, see Data)
  output/experiments/              derived results: summaries, manifests, paired statistics, audits
  tests/                           pytest suite
figures/graphical_abstract/        Figure 1 and the numbers behind it
slurm/                             the job scripts used to produce the runs (vLLM server and clients)
task/                              preregistrations (counterfactual, placebo), MIMIC data policy, clinician reviews
```

Arm codes in the result folders map to the names in the paper:

| code | paper name | code | paper name |
|---|---|---|---|
| A1 | Note only | E1 | Blind Program-Solve |
| A2 | Note only with gold variables | E4 | Program-Solve |
| A3 | Open-book arithmetic | E5 | Program-Solve + syntax |
| A3b | Page without formula | E1V / E1R / E1RV | Blind + vote / repair / both |
| A4 | Gold-Solve library | E4R | Program-Solve + repair turn |
| A5 / AR | Extract-Solve library (given / recalled) | A6 | Formulate-Solve tree |

## Setup

Python 3.12:

```bash
cd gpt_and_med_lm_evaluation
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-py312.txt pytest
python -m pytest tests -q
```

## Rebuilding the tables and figures

The supplement tables are generated, not typed by hand. Each script reads the committed per-case results and
writes LaTeX or CSV:

```bash
cd gpt_and_med_lm_evaluation
python analysis/build_supplement_tables.py      # output/experiments/supplement_tables.tex
python analysis/build_external_tables.py        # output/experiments/supplement_external_tables.tex
python analysis/paper_paired_stats.py           # paired gaps, McNemar, permutation and cluster CIs
python analysis/build_router_figure.py          # the risk-coverage figure
python analysis/clinician_reviews.py            # inter-rater agreement for the clinician reviews
```

Every other script in `analysis/` produces one audit or table, as its docstring says.
`output/experiments/reproducibility_ledger.csv` lists every run with its commit, model, seed and
manifest.

Most of these scripts need the per-row result files (`results_*.csv`). Those are not in git (see below).

## Per-row results (separate archive)

The per-case, per-seed outputs (`results_*.csv`, 1,530 files, about 8.4 GB uncompressed) are published as one
compressed archive, `deterministic_mathsolver_results.tar.zst`, on Zenodo
([doi:10.5281/zenodo.25216981](https://doi.org/10.5281/zenodo.25216981)). To download it, unpack it at the repository root and
check every file against its checksum:

```bash
bash fetch_results.sh                                  # download, unpack, verify
bash fetch_results.sh deterministic_mathsolver_results.tar.zst # or use a copy you already have
```

The files land under `gpt_and_med_lm_evaluation/output/experiments/`, next to their manifests and summaries.
To unpack by hand: `zstd -dc deterministic_mathsolver_results.tar.zst | tar -x`.

Most files in the archive are byte-identical to the original runs. Two kinds of file are not:

- **CMedCalc-Bench rows** keep every column, but each free-text cell that carries or could quote the case
  is replaced by `[redacted]`: the note, the gold variables and explanation, and the model's raw text,
  rationales and extraction JSON. Empty cells stay empty. Scores, parsed predictions and run metadata are
  untouched. To rebuild the cases from the source, run `python adapters/cmedcalc_adapter.py`; it downloads the
  pinned commit.
- **MIMIC-IV rows** are redacted with `analysis/redact_mimic_results.py`. A redacted row has no note text,
  no gold variables and no model free text, and its admission id is replaced by a keyed hash, so rows still
  pair across arms and seeds.

`RESULTS_ARCHIVE_REDACTION.md` in the archive gives the exact counts.

## Re-running the experiments

Models are served with vLLM behind an OpenAI-compatible endpoint (`slurm/vllm_server_generic.slurm`). The
client scripts in `slurm/` call the runner once per (arm, seed). For example:

```bash
cd gpt_and_med_lm_evaluation
python prepare_hf_medcalc_bench.py
export OPENAI_COMPATIBLE_BASE_URL=http://<host>:<port>/v1
python run_medcalc_bench_free_text.py --provider openai_compatible --model Qwen/Qwen2.5-7B-Instruct \
  --method medcalc_tool_program_solve --program-formula-given --seed 42 --split test --sample-size 0
```

Paths in the slurm scripts and in the committed run manifests have been replaced by placeholders
(`/path/to/repo`, `/path/to/models`, ...). Set them to your own paths.

## Data

- **MedCalc-Bench-Verified** is downloaded from Hugging Face by `prepare_hf_medcalc_bench.py`.
- **CMedCalc-Bench** (Zhang, Zhu and Wu, EMNLP 2025) is used for research evaluation only. Its case text is
  not redistributed here. See `datasets/cmedcalc_numeric/README.md`.
- **MIMIC-IV** needs PhysioNet credentialed access. The adapters build the cases from your own copy. Under the
  MIMIC data use agreement the notes were only ever sent to locally served open-weight models
  (`task/MIMIC_DATA_POLICY.md`). No MIMIC text is in this repository or in the archive.
- **Counterfactual set** (`datasets/medcalc_counterfactual_v130/`): the edited and original MedCalc-Bench
  v1.3.0 cases used for the preregistered counterfactual test.

## Clinician reviews

`annotation/returned/` holds the review sheets exactly as the clinicians returned them.
`task/CLINICIAN_REVIEWS.md` explains who reviewed what. The tidy versions and the agreement statistics are
under `output/experiments/error_severity/`, `failure_audit/` and `riskcalcs_audit/`.

## License

- **Code and project results:** MIT (`LICENSE`). Third-party data terms are summarised in `NOTICE`.
- **Counterfactual set** (`gpt_and_med_lm_evaluation/datasets/medcalc_counterfactual_v130/`): derived from
  MedCalc-Bench, so it is distributed under the same licence, CC BY-SA 4.0.
- **CMedCalc-Bench metadata** (`gpt_and_med_lm_evaluation/datasets/cmedcalc_numeric/`): the source has no
  licence file and restricts the data to research evaluation. No case text is included here.
- **Per-row results archive on Zenodo:** CC BY-SA 4.0.
- **MIMIC-IV:** subject to the PhysioNet credentialed data use agreement. No MIMIC text is distributed.
