#!/bin/bash
#SBATCH --job-name=repair_turn_e4r
#SBATCH --partition=mit_normal
#SBATCH --array=0-4
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/repair_turn_e4r_%A_%a.out
#
# Issue #171 (M1.2): the repair turn (show the executor's error, one corrective
# turn) already exists and is already arm-agnostic -- --program-open-book and
# --program-repair-attempts compose with no runner change (confirmed by
# tests/test_program_solve.py's
# test_repair_combines_with_open_book_e4r_keeps_formula_and_retries_once).
# This script is the one group that combination needs: E4R = E4 (formula +
# gold variables given) + one repair attempt, five seeds, the full 1,100-case
# test set. CPU/API-bound only: the model is served by
# slurm/vllm_server_generic.slurm (or slurm/vllm_server.slurm for a TP>1
# checkpoint) on a GPU node, found through logs/endpoints/<port>.url.
#
# --tool-program-max-tokens 2048 matches the committed E4 runs for qwen and
# qwen32b exactly (confirmed from their run_manifest_*.json): using any other
# cap here would conflate "repair helped" with "a different token budget
# helped", the same mistake issue #163 already flagged once.
#
#   FAMILY=qwen     MODEL=Qwen/Qwen2.5-7B-Instruct         PORTS=8001 sbatch slurm/repair_turn_e4r.slurm
#   FAMILY=qwen32b  MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ    PORTS=8011 sbatch slurm/repair_turn_e4r.slurm
#   FAMILY=qwencoder MODEL=Qwen/Qwen2.5-Coder-7B-Instruct  PORTS=8101 sbatch slurm/repair_turn_e4r.slurm
#
# Submit this from a worktree pinned to one commit: the runner's checkpoint
# hash includes its own source sha, so editing the runner while tasks are
# queued silently invalidates their checkpoints.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"
mkdir -p logs

# The venv is not tracked, so a fresh worktree has none; point at the shared
# client venv (same pattern as slurm/qwencoder_ladder.slurm).
CLIENT_VENV_PATH="${CLIENT_VENV_PATH:?set CLIENT_VENV_PATH to a client venv, e.g. /path/to/repo/gpt_and_med_lm_evaluation/.venv312}"
source "${CLIENT_VENV_PATH}/bin/activate"

# One throwaway cache per task so five tasks starting together do not race on
# one dataset cache.
export HF_HOME="/tmp/hf_home_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$HF_HOME"

FAMILY="${FAMILY:?set FAMILY (qwen, qwen32b, qwencoder, ...)}"
MODEL="${MODEL:?set MODEL to the model id the server was started with}"
PORTS="${PORTS:?set PORTS to the server port(s) whose logs/endpoints/<port>.url to read}"
OUTPUT_BASE="${OUTPUT_BASE:-output/experiments/medcalc_bench_decomp_ladder_${FAMILY}}"
ENDPOINT_DIR="${ENDPOINT_DIR:-/path/to/repo/logs/endpoints}"

SEEDS=(42 43 44 45 46)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 5))]}

ARM=E4R
METHOD=medcalc_tool_program_solve
EXTRA=(--tool-program-max-tokens "${PROGRAM_MAX_TOKENS:-2048}" --program-open-book --program-repair-attempts 1)

# Skip a seed that already finished: a finished run leaves results_*_s<seed>.csv,
# a half-done one leaves only a checkpoint, which the runner resumes on its own.
RESULTS_DIR="${OUTPUT_BASE}/${ARM}/test/openai_compatible/free_text/${METHOD}/${MODEL//\//_}/all"
if compgen -G "${RESULTS_DIR}/results_*_s${SEED}.csv" >/dev/null; then
  echo "SKIP: ${ARM} seed ${SEED} already has results in ${RESULTS_DIR}"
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

ENDPOINT_WAIT_SECONDS="${ENDPOINT_WAIT_SECONDS:-3600}"
deadline=$(( $(date +%s) + ENDPOINT_WAIT_SECONDS ))
until url=$(resolve_endpoint); do
  [ "$(date +%s)" -ge "${deadline}" ] && { echo "no vLLM endpoint answered within ${ENDPOINT_WAIT_SECONDS}s (ports: ${PORTS})"; exit 1; }
  sleep 30
done
export OPENAI_COMPATIBLE_BASE_URL="${url}"
echo "USING ENDPOINT ${OPENAI_COMPATIBLE_BASE_URL}"
echo "TASK=${SLURM_ARRAY_TASK_ID} FAMILY=${FAMILY} ARM=${ARM} METHOD=${METHOD} SEED=${SEED} MODEL=${MODEL}"

python run_medcalc_bench_free_text.py \
  --provider openai_compatible \
  --model "${MODEL}" \
  --method "${METHOD}" \
  --seed "${SEED}" \
  --split test \
  --sample-size 0 \
  --calculator-subset all \
  --n-batches 1 \
  --retry-attempts 3 \
  --retry-delay 60 \
  --api-delay 1 \
  --output-root "${OUTPUT_BASE}/${ARM}" \
  "${EXTRA[@]}"

echo "Done: arm=${ARM} seed=${SEED}"
