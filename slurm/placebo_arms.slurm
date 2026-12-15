#!/bin/bash
#SBATCH --job-name=placebo_arms
#SBATCH --partition=mit_normal
#SBATCH --array=0-24
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --requeue
#SBATCH --output=logs/placebo_arms_%A_%a.out
#
# Issue #42: wrong-formula and name-obfuscated placebo arms for one open-weights model. Five formula modes x five
# seeds, the single-call medcalc_open_book method at the preregistered protocol (task/PLACEBO_PREREGISTRATION.md):
# 250-word note, --max-tokens 4096, gold entities, 1,100 test cases, one output root per mode so the arms cannot
# overwrite each other. CPU/API-bound only; the model is served by slurm/vllm_server_generic.slurm and found through
# logs/endpoints/<port>.url (rewritten by a requeued server).
#
# TASK = MODE_INDEX * 5 + SEED_INDEX:
#   0-4 correct  5-9 sibling_wrong  10-14 unrelated_fluent  15-19 name_obfuscated  20-24 shuffled_tokens
#
#   FAMILY=qwen    MODEL=Qwen/Qwen2.5-7B-Instruct                PORTS=8201 CLIENT_VENV_PATH=... sbatch slurm/placebo_arms.slurm
#   FAMILY=mistral MODEL=mistralai/Mistral-7B-Instruct-v0.3      PORTS=8202 CLIENT_VENV_PATH=... sbatch slurm/placebo_arms.slurm
#
# Submit from a worktree pinned to one commit: the runner's checkpoint hash includes its own source hash, so editing
# the runner while tasks are queued silently invalidates their checkpoints. A finished seed is skipped; a half-done
# one resumes from its checkpoint.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"
mkdir -p logs

CLIENT_VENV_PATH="${CLIENT_VENV_PATH:?set CLIENT_VENV_PATH to a client venv, e.g. /path/to/repo/gpt_and_med_lm_evaluation/.venv312}"
source "${CLIENT_VENV_PATH}/bin/activate"

# One throwaway dataset cache per task so concurrent tasks do not race on one cache.
export HF_HOME="/tmp/hf_home_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$HF_HOME"

FAMILY="${FAMILY:?set FAMILY (qwen or mistral)}"
MODEL="${MODEL:?set MODEL to the model id the server was started with}"
PORTS="${PORTS:?set PORTS to the server port(s) whose logs/endpoints/<port>.url to read}"
OUTPUT_BASE="${OUTPUT_BASE:-output/experiments/medcalc_placebo}"
ENDPOINT_DIR="${ENDPOINT_DIR:-/path/to/repo/logs/endpoints}"
MAPPING_SEED="${MAPPING_SEED:-0}"

MODES=(correct sibling_wrong unrelated_fluent name_obfuscated shuffled_tokens)
SEEDS=(42 43 44 45 46)
MODE=${MODES[$((SLURM_ARRAY_TASK_ID / 5))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 5))]}

RESULTS_DIR="${OUTPUT_BASE}/${MODE}/test/openai_compatible/free_text/medcalc_open_book/${MODEL//\//_}/all"
if compgen -G "${RESULTS_DIR}/results_*_s${SEED}.csv" >/dev/null; then
  echo "SKIP: ${MODE} seed ${SEED} already has results in ${RESULTS_DIR}"
  exit 0
fi

resolve_endpoint () {
  for p in ${PORTS}; do
    f="${ENDPOINT_DIR}/${p}.url"
    [ -f "${f}" ] || continue
    u=$(cat "${f}" 2>/dev/null)
    [ -n "${u}" ] && curl -sf --max-time 10 "${u}/models" >/dev/null 2>&1 && { echo "${u}"; return 0; }
  done
  return 1
}

ENDPOINT_WAIT_SECONDS="${ENDPOINT_WAIT_SECONDS:-43200}"
deadline=$(( $(date +%s) + ENDPOINT_WAIT_SECONDS ))
until url=$(resolve_endpoint); do
  [ "$(date +%s)" -ge "${deadline}" ] && { echo "no vLLM endpoint answered within ${ENDPOINT_WAIT_SECONDS}s (ports: ${PORTS})"; exit 1; }
  sleep 30
done
export OPENAI_COMPATIBLE_BASE_URL="${url}"
echo "USING ENDPOINT ${OPENAI_COMPATIBLE_BASE_URL}"

# Provenance sidecars the server published next to its endpoint file (#22).
RESOLVED_PORT="${url##*:}"; RESOLVED_PORT="${RESOLVED_PORT%%/*}"
VLLM_VERSION_FILE="${ENDPOINT_DIR}/${RESOLVED_PORT}.vllm_version"
REVISION_FILE="${ENDPOINT_DIR}/${RESOLVED_PORT}.checkpoint_revision"
[ -s "${VLLM_VERSION_FILE}" ] && export OPENAI_COMPATIBLE_VLLM_VERSION="$(cat "${VLLM_VERSION_FILE}")" || echo "no vllm_version sidecar at ${VLLM_VERSION_FILE}"
[ -s "${REVISION_FILE}" ] && export OPENAI_COMPATIBLE_MODEL_REVISION="$(cat "${REVISION_FILE}")" || echo "no checkpoint_revision sidecar at ${REVISION_FILE}"
echo "TASK=${SLURM_ARRAY_TASK_ID} FAMILY=${FAMILY} MODE=${MODE} SEED=${SEED} MAPPING_SEED=${MAPPING_SEED} MODEL=${MODEL}"

python run_medcalc_bench_free_text.py \
  --provider openai_compatible \
  --model "${MODEL}" \
  --method medcalc_open_book \
  --formula-mode "${MODE}" \
  --formula-mapping-seed "${MAPPING_SEED}" \
  --seed "${SEED}" \
  --split test \
  --sample-size 0 \
  --calculator-subset all \
  --n-batches 1 \
  --retry-attempts 3 \
  --retry-delay 60 \
  --api-delay 1 \
  --max-case-words 250 \
  --max-tokens 4096 \
  --output-root "${OUTPUT_BASE}/${MODE}"

echo "Done: mode=${MODE} seed=${SEED}"
