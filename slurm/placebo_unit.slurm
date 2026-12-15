#!/bin/bash
#SBATCH --job-name=placebo_unit
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --output=logs/placebo_unit_%A_%a.out
#
# Issue #42, one self-contained work unit per array task: its own vLLM server on the allocated L40S plus the five
# seed clients of one (model, formula mode), against 127.0.0.1. No endpoint file, no human in the loop: SLURM starts the
# next task the instant one ends (MIT Engaging playbook: arrays deeper than the per-user GPU cap, on both partitions).
#
# Unit u: model = u % 2 (0 Qwen2.5-7B-Instruct, 1 Mistral-7B-Instruct-v0.3), mode = u / 2
#   (0 correct, 1 sibling_wrong, 2 unrelated_fluent, 3 name_obfuscated, 4 shuffled_tokens): 10 units.
# UNITS is the list of unit ids this array covers; array task i runs UNITS[i]. Two arrays at once, e.g.
#   UNITS="0 1 2 3 4 5" sbatch --partition=mit_preemptable --time=20:00:00 --array=0-5 slurm/placebo_unit.slurm
#   UNITS="6 7 8 9"     sbatch --partition=mit_normal_gpu  --time=05:30:00 --array=0-3 slurm/placebo_unit.slurm
# A unit takes about 4 h on one L40S (5 seeds x 1,100 calls); a finished seed is skipped, a half-done one resumes from
# its checkpoint, so a requeue or a resubmission only redoes what is missing. If every seed is done the unit exits
# before starting the server.
#
# Protocol (task/PLACEBO_PREREGISTRATION.md): medcalc_open_book, 250-word note, --max-tokens 4096, gold entities,
# seeds 42-46, one output root per mode. Submit from a worktree pinned to one commit (the checkpoint hash includes the
# runner's own source hash).
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
MAIN_ROOT="${MAIN_ROOT:-/path/to/repo}"       # holds .venv-vllm and .venv312 (untracked)
CLIENT_VENV_PATH="${CLIENT_VENV_PATH:-${MAIN_ROOT}/gpt_and_med_lm_evaluation/.venv312}"
OUTPUT_BASE="${OUTPUT_BASE:-output/experiments/medcalc_placebo}"
SAMPLE_SIZE="${SAMPLE_SIZE:-0}"                                         # 20 for a smoke test; 0 = all 1,100 cases
MAPPING_SEED="${MAPPING_SEED:-0}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"
mkdir -p logs

MODELS=("Qwen/Qwen2.5-7B-Instruct" "mistralai/Mistral-7B-Instruct-v0.3")
MODES=(correct sibling_wrong unrelated_fluent name_obfuscated shuffled_tokens)
SEEDS=(42 43 44 45 46)
read -r -a UNIT_LIST <<< "${UNITS:?set UNITS to the unit ids of this array}"
UNIT=${UNIT_LIST[${SLURM_ARRAY_TASK_ID}]}
MODEL=${MODELS[$((UNIT % 2))]}
MODE=${MODES[$((UNIT / 2))]}
RESULTS_DIR="${OUTPUT_BASE}/${MODE}/test/openai_compatible/free_text/medcalc_open_book/${MODEL//\//_}/all"

TODO=()
for s in "${SEEDS[@]}"; do
  compgen -G "${RESULTS_DIR}/results_*_s${s}.csv" >/dev/null || TODO+=("$s")
done
echo "UNIT=${UNIT} MODEL=${MODEL} MODE=${MODE} node=$(hostname) job=${SLURM_JOB_ID} seeds still to run: ${TODO[*]:-none}"
[ "${#TODO[@]}" -eq 0 ] && { echo "SKIP: every seed of ${MODE} for ${MODEL} already has results"; exit 0; }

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

SERVER_LOG="logs/placebo_unit_${SLURM_JOB_ID}_server.log"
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
    --seed "${s}" --split test --sample-size "${SAMPLE_SIZE}" --calculator-subset all --n-batches 1 \
    --retry-attempts 3 --retry-delay 60 --api-delay 0 --max-case-words 250 --max-tokens 4096 \
    --output-root "${OUTPUT_BASE}/${MODE}" > "logs/placebo_unit_${SLURM_JOB_ID}_s${s}.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" || { echo "client for seed ${TODO[$i]} failed; see logs/placebo_unit_${SLURM_JOB_ID}_s${TODO[$i]}.log"; FAIL=1; }
done
[ "${FAIL}" -eq 0 ] && echo "Done: unit ${UNIT} (${MODE}, ${MODEL})" || exit 1
