#!/bin/bash
#SBATCH --job-name=qwencoder_ladder
#SBATCH --partition=mit_normal
#SBATCH --array=0-14
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/qwencoder_ladder_%A_%a.out
#
# Issue #170: Qwen2.5-Coder-7B-Instruct against base Qwen2.5-7B-Instruct, three arms,
# five seeds, full 1,100-case test set. CPU/API-bound only: the model is served by
# slurm/vllm_server_generic.slurm on a GPU node, found through logs/endpoints/<port>.url
# (the file a requeued server rewrites when it lands on a new node).
#
# GROUP = task_id / 5, SEED = SEEDS[task_id % 5]. The arm flags are copied from the runs
# that produced the committed base-7B numbers, so the only difference is the model:
#   0  A3  medcalc_open_book          --max-case-words 0 --max-tokens 4096     (slurm/modal_rerun.slurm)
#   1  E4  medcalc_tool_program_solve --program-open-book, 2048 program tokens (modal_rerun.slurm; the
#                                     committed manifests record 2048)
#   2  E1  medcalc_tool_program_solve blind, 250-word note, 1024 program tokens (slurm/formulate_dev.slurm)
#
#   FAMILY=qwencoder MODEL=Qwen/Qwen2.5-Coder-7B-Instruct PORTS=8101 sbatch slurm/qwencoder_ladder.slurm
#
# Server-effect calibration (the committed base-7B runs came from Modal, not this server): the
# same E4 and A3 for base 7B, seed 42 only, into a separate output tree so it cannot be read as
# the Modal data:
#   FAMILY=qwenbase_orcd MODEL=Qwen/Qwen2.5-7B-Instruct PORTS=8102 sbatch --array=0,5 slurm/qwencoder_ladder.slurm
#
# Submit this from a worktree pinned to one commit: the runner's checkpoint hash includes its own
# source sha, so editing the runner while tasks are queued silently invalidates their checkpoints.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"
mkdir -p logs

# The venv is not tracked, so the worktree has none; point at the shared client venv.
CLIENT_VENV_PATH="${CLIENT_VENV_PATH:?set CLIENT_VENV_PATH to a client venv, e.g. /path/to/repo/gpt_and_med_lm_evaluation/.venv312}"
source "${CLIENT_VENV_PATH}/bin/activate"

# One throwaway cache per task, as slurm/phase2_qwen_decomp_ladder.slurm does, so five tasks
# starting together do not race on one dataset cache.
export HF_HOME="/tmp/hf_home_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$HF_HOME"

FAMILY="${FAMILY:?set FAMILY, e.g. qwencoder, qwenbase_orcd, qwen72b, llama, medgemma4b, medgemma27b}"
MODEL="${MODEL:?set MODEL to the model id the server was started with}"
PORTS="${PORTS:?set PORTS to the server port(s) whose logs/endpoints/<port>.url to read}"
OUTPUT_BASE="${OUTPUT_BASE:-output/experiments/medcalc_bench_decomp_ladder_${FAMILY}}"
ENDPOINT_DIR="${ENDPOINT_DIR:-/path/to/repo/logs/endpoints}"

SEEDS=(42 43 44 45 46)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 5))]}
GROUP=$((SLURM_ARRAY_TASK_ID / 5))

case ${GROUP} in
  0) ARM=A3; METHOD=medcalc_open_book;          EXTRA=(--max-case-words 0 --max-tokens 4096) ;;
  1) ARM=E4; METHOD=medcalc_tool_program_solve; EXTRA=(--tool-program-max-tokens "${PROGRAM_MAX_TOKENS:-2048}" --program-open-book) ;;
  2) ARM=E1; METHOD=medcalc_tool_program_solve; EXTRA=(--max-case-words 250 --tool-extraction-max-case-words 0 --tool-program-max-tokens "${E1_PROGRAM_MAX_TOKENS:-1024}") ;;
  *) echo "unknown group ${GROUP} (task ${SLURM_ARRAY_TASK_ID})"; exit 1 ;;
esac

# Skip a seed that already finished: a finished run leaves results_*_s<seed>.csv, a half-done one
# leaves only a checkpoint, which the runner resumes on its own.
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

# Provenance sidecars the server published next to its endpoint file (#22):
# pass them through so the manifest records the real vllm build and HF
# checkpoint revision instead of nulls. Missing/empty sidecars are skipped,
# not fatal -- the manifest falls back to its own None/absent behavior.
# RESOLVED_PORT can't be set as a side effect inside resolve_endpoint(): the
# `url=$(resolve_endpoint)` call runs the function in a subshell, so any
# variable assignment inside it never reaches this shell. Parse it back out
# of the resolved URL instead (http://host:PORT/v1).
RESOLVED_PORT="${url##*:}"; RESOLVED_PORT="${RESOLVED_PORT%%/*}"
VLLM_VERSION_FILE="${ENDPOINT_DIR}/${RESOLVED_PORT}.vllm_version"
REVISION_FILE="${ENDPOINT_DIR}/${RESOLVED_PORT}.checkpoint_revision"
if [ -s "${VLLM_VERSION_FILE}" ]; then
  export OPENAI_COMPATIBLE_VLLM_VERSION="$(cat "${VLLM_VERSION_FILE}")"
else
  echo "no vllm_version sidecar at ${VLLM_VERSION_FILE}"
fi
if [ -s "${REVISION_FILE}" ]; then
  export OPENAI_COMPATIBLE_MODEL_REVISION="$(cat "${REVISION_FILE}")"
else
  echo "no checkpoint_revision sidecar at ${REVISION_FILE}"
fi
echo "TASK=${SLURM_ARRAY_TASK_ID} FAMILY=${FAMILY} GROUP=${GROUP} ARM=${ARM} METHOD=${METHOD} SEED=${SEED} MODEL=${MODEL}"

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
  "${EXTRA[@]}" \
  ${COMMON_ARGS:-}

echo "Done: arm=${ARM} seed=${SEED}"
