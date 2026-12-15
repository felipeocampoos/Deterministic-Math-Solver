#!/bin/bash
#SBATCH --job-name=placebo_map
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --output=logs/placebo_map_%A_%a.out
#
# Issue #42, mapping-seed sensitivity of sibling_wrong (task/PLACEBO_PREREGISTRATION.md, "Mapping seeds"). One
# self-contained unit per array task: its own vLLM server on the allocated L40S plus the five seed clients of one
# (model, mapping seed) on the 400 cases of the pre-specified 20-calculator subset (mapping_subset_ids.csv).
# Unit u: model = u % 2 (0 Qwen2.5-7B-Instruct, 1 Mistral-7B-Instruct-v0.3), mapping seed = 1 + u / 2 (1 or 2): 4 units.
#   sbatch --partition=mit_preemptable --time=06:00:00 --array=0-3 slurm/placebo_map_unit.slurm
# Mapping seed 0 is the primary sibling_wrong run (medcalc_placebo/sibling_wrong); the analysis restricts it to the
# same 400 ids. A finished seed is skipped and a half-done one resumes from its checkpoint.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
MAIN_ROOT="${MAIN_ROOT:-/path/to/repo}"       # holds .venv-vllm and .venv312 (untracked)
CLIENT_VENV_PATH="${CLIENT_VENV_PATH:-${MAIN_ROOT}/gpt_and_med_lm_evaluation/.venv312}"
OUTPUT_BASE="${OUTPUT_BASE:-output/experiments/medcalc_placebo_mapping}"
IDS_FILE="${IDS_FILE:-output/experiments/medcalc_placebo/mapping_subset_ids.csv}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"
mkdir -p logs

MODELS=("Qwen/Qwen2.5-7B-Instruct" "mistralai/Mistral-7B-Instruct-v0.3")
SEEDS=(42 43 44 45 46)
UNIT=${SLURM_ARRAY_TASK_ID}
MAPPING_SEED=$((1 + UNIT / 2))
MODE=sibling_wrong
MODEL=${MODELS[$((UNIT % 2))]}
RESULTS_DIR="${OUTPUT_BASE}/map${MAPPING_SEED}/test/openai_compatible/free_text/medcalc_open_book/${MODEL//\//_}/mapping_subset_ids_all"

TODO=()
for s in "${SEEDS[@]}"; do
  compgen -G "${RESULTS_DIR}/results_*_s${s}.csv" >/dev/null || TODO+=("$s")
done
echo "UNIT=${UNIT} MODEL=${MODEL} MAPPING_SEED=${MAPPING_SEED} node=$(hostname) job=${SLURM_JOB_ID} seeds still to run: ${TODO[*]:-none}"
[ "${#TODO[@]}" -eq 0 ] && { echo "SKIP: every seed of mapping ${MAPPING_SEED} for ${MODEL} already has results"; exit 0; }

# --- the server, on this node's GPU, on a port that cannot clash with another task on the same node -----------------
PORT=$((20000 + SLURM_JOB_ID % 20000))
set +u; module load cuda/13.0.1; set -u
source "${MAIN_ROOT}/gpt_and_med_lm_evaluation/.venv-vllm/bin/activate"
export CPATH="/path/to/miniforge/pkgs/python-3.12.3-hab00c5b_0_cpython/include/python3.12:${CPATH:-}"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
VLLM_VERSION="$(python -c "from importlib.metadata import version; print(version('vllm'))" 2>/dev/null || true)"
MODEL_REVISION="$(python -c "
from huggingface_hub import HfApi
try:
    print(HfApi().model_info('${MODEL}').sha)
except Exception:
    print('', end='')
" 2>/dev/null || true)"

SERVER_LOG="logs/placebo_map_${SLURM_JOB_ID}_server.log"
vllm serve "${MODEL}" --port "${PORT}" --max-model-len 8192 --gpu-memory-utilization 0.90 --enforce-eager > "${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true; wait ${SERVER_PID} 2>/dev/null || true' EXIT
deactivate

deadline=$(( $(date +%s) + 1500 ))
until curl -sf --max-time 5 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; do
  kill -0 "${SERVER_PID}" 2>/dev/null || { echo "vLLM exited before answering; tail of ${SERVER_LOG}:"; tail -n 25 "${SERVER_LOG}"; exit 1; }
  [ "$(date +%s)" -ge "${deadline}" ] && { echo "vLLM did not answer within 1500 s"; tail -n 25 "${SERVER_LOG}"; exit 1; }
  sleep 10
done
echo "server up on 127.0.0.1:${PORT} (vllm ${VLLM_VERSION}, revision ${MODEL_REVISION:-unknown})"

# --- the clients: one per missing seed ---------------------------------------------------------------------------------
export OPENAI_COMPATIBLE_BASE_URL="http://127.0.0.1:${PORT}/v1"
export OPENAI_COMPATIBLE_VLLM_VERSION="${VLLM_VERSION}" OPENAI_COMPATIBLE_MODEL_REVISION="${MODEL_REVISION}"
PIDS=()
for s in "${TODO[@]}"; do
  HF_HOME="/tmp/hf_home_${SLURM_JOB_ID}_${s}" "${CLIENT_VENV_PATH}/bin/python" run_medcalc_bench_free_text.py \
    --provider openai_compatible --model "${MODEL}" --method medcalc_open_book \
    --formula-mode "${MODE}" --formula-mapping-seed "${MAPPING_SEED}" \
    --seed "${s}" --split test --sample-size 0 --case-ids-file "${IDS_FILE}" --calculator-subset all --n-batches 1 \
    --retry-attempts 3 --retry-delay 60 --api-delay 0 --max-case-words 250 --max-tokens 4096 \
    --output-root "${OUTPUT_BASE}/map${MAPPING_SEED}" > "logs/placebo_map_${SLURM_JOB_ID}_s${s}.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" || { echo "client for seed ${TODO[$i]} failed; see logs/placebo_map_${SLURM_JOB_ID}_s${TODO[$i]}.log"; FAIL=1; }
done
[ "${FAIL}" -eq 0 ] && echo "Done: unit ${UNIT} (mapping ${MAPPING_SEED}, ${MODEL})" || exit 1
