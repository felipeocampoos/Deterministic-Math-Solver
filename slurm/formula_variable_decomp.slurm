#!/bin/bash
#SBATCH --job-name=formula_variable_decomp
#SBATCH --partition=mit_normal
#SBATCH --array=0-9
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/formula_variable_decomp_%A_%a.out
#
# Decomposes Blind Program-Solve's confound (E1 recalls the formula AND
# extracts variables, together) into its two missing cells, matching the
# reviewer's request to separate formula-recall failure from variable-
# extraction failure. Full 1,100-case set, five seeds, same protocol as
# modal_rerun.slurm's E4/E5 (this script is CPU/API-bound only; the GPU
# server for each family runs on Modal, gpt_and_med_lm_evaluation/modal_apps/
# vllm_server_app.py -- no --gres request here).
#
# GROUP = task_id / 5, SEED = SEEDS[task_id % 5]:
#   0  E1F  medcalc_tool_program_solve --program-formula-given   formula given, variables extracted
#   1  E1E  medcalc_tool_program_solve --program-entities-given  formula recalled, variables given
#
# Complementary, already-committed, zero-cost evidence for the arithmetic
# route's analogous decomposition: A3 (both given) vs A3b (formula
# suppressed, variables given) under medcalc_bench_decomp_ladder_<family>/.
# There is no "formula given, variables extracted" cell for the arithmetic
# route either; if that one is ever wanted, medcalc_open_book already
# supports --entity-mode none with --suppress-formula left off.
#
#   FAMILY=qwen    MODEL=Qwen/Qwen2.5-7B-Instruct            BASE_URL=https://<modal-user>--medcalc-qwen7b.modal.run/v1      sbatch --array=0-9%6 slurm/formula_variable_decomp.slurm
#   FAMILY=qwen32b MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ        BASE_URL=https://<modal-user>--medcalc-qwen32b-awq.modal.run/v1 sbatch --array=0-9%6 slurm/formula_variable_decomp.slurm
#
# ORCD fallback (no Modal endpoint reachable): drop BASE_URL, set PORTS to a
# locally submitted vllm_server.slurm job's port, and swap the curl check
# below for formulate_dev.slurm's resolve_endpoint() polling loop.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"
mkdir -p logs

# medcalc-vllm is Sebastian's personal conda env, not available under this
# account -- CLIENT_VENV_PATH activates a plain venv instead when set (same
# override already used in formulate_dev.slurm/modal_rerun.slurm).
CLIENT_VENV_PATH="${CLIENT_VENV_PATH:-}"
if [ -n "${CLIENT_VENV_PATH}" ]; then
  source "${CLIENT_VENV_PATH}/bin/activate"
else
  module load miniforge/23.11.0-0
  source activate "${CLIENT_ENV:-medcalc-vllm}"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi
[ -z "${HF_HOME:-}" ] && echo "warning: HF_HOME unset, dataset caches under \$HOME" >&2

FAMILY="${FAMILY:?set FAMILY (qwen, qwen32b)}"
MODEL="${MODEL:?set MODEL to the model id}"
BASE_URL="${BASE_URL:?set BASE_URL to this family Modal HTTPS URL, e.g. https://<modal-user>--medcalc-qwen7b.modal.run/v1}"
OUTPUT_BASE="${OUTPUT_BASE:-output/experiments/medcalc_bench_decomp_ladder_${FAMILY}}"

# A Modal endpoint scales to zero when idle (e.g. while this job sat queued
# behind other work) and a cold start, especially for the 32B model, can take
# several minutes -- a single 30s check killed the first attempt at this arm.
# Poll instead of a one-shot check.
ENDPOINT_WAIT_SECONDS="${ENDPOINT_WAIT_SECONDS:-420}"
deadline=$(( $(date +%s) + ENDPOINT_WAIT_SECONDS ))
until curl -sf --max-time 30 "${BASE_URL}/models" >/dev/null 2>&1; do
  [ "$(date +%s)" -ge "${deadline}" ] && { echo "Modal endpoint ${BASE_URL} did not answer /models within ${ENDPOINT_WAIT_SECONDS}s"; exit 1; }
  sleep 15
done
export OPENAI_COMPATIBLE_BASE_URL="${BASE_URL}"

SEEDS=(42 43 44 45 46)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 5))]}
GROUP=$((SLURM_ARRAY_TASK_ID / 5))

case ${GROUP} in
  0) ARM=E1F; METHOD=medcalc_tool_program_solve; EXTRA=(--tool-program-max-tokens "${PROGRAM_MAX_TOKENS:-1024}" --program-formula-given) ;;
  1) ARM=E1E; METHOD=medcalc_tool_program_solve; EXTRA=(--tool-program-max-tokens "${PROGRAM_MAX_TOKENS:-1024}" --program-entities-given) ;;
  *) echo "unknown group ${GROUP} (task ${SLURM_ARRAY_TASK_ID})"; exit 1 ;;
esac

echo "TASK=${SLURM_ARRAY_TASK_ID} FAMILY=${FAMILY} GROUP=${GROUP} ARM=${ARM} METHOD=${METHOD} SEED=${SEED}"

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

echo "Done: group=${GROUP} arm=${ARM} seed=${SEED}"
