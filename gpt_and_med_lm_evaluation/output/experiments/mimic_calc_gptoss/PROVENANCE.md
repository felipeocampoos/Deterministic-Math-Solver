# Provenance for `mimic_calc_gptoss` and `mimic_calc_v2_gptoss` (#258)

All 30 MIMIC-IV calculator runs for `openai/gpt-oss-120b` across v1 (`mimic_calc_gptoss`, 226 cases x 5 seeds across arms `A3`, `E4`, and `E1`) and v2 (`../mimic_calc_v2_gptoss`, 259 cases x 5 seeds across arms `A3`, `E4`, and `E1`) were executed on 14 Nov 2026 on the MIT ORCD cluster under SLURM job `29104759`.

- **Local serving only**: `openai/gpt-oss-120b` (revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`) was served locally via `vLLM 0.28.0` with `HF_HUB_OFFLINE=1` on MIT ORCD GPU nodes `node4301` (`http://node4301:8237/v1`, `1x NVIDIA H200`) and `node4900` (`http://node4900:8237/v1`, `1x NVIDIA H200`). The job started on `node4301`, was preempted mid-run, and resumed from checkpoint to completion on `node4900`.
- **Data-use boundary**: No external API calls were made, and no MIMIC-IV text or patient variables left MIT ORCD. Unredacted outputs and `run_manifest_*.json` files stay on ORCD; only redacted per-case evaluation CSVs (`analysis/redact_mimic_results.py`) are committed here.
