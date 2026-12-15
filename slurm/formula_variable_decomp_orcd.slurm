#!/bin/bash
#SBATCH --job-name=formula_variable_decomp_orcd
#SBATCH --partition=mit_preemptable
#SBATCH --array=0-9%6
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --requeue
#SBATCH --output=logs/formula_variable_decomp_orcd_%A_%a.out
#
# Same two decomposition arms as slurm/formula_variable_decomp.slurm (E1F:
# formula given, variables extracted; E1E: variables given, formula
# recalled), but against an ORCD-hosted vLLM server (slurm/
# vllm_server_generic.slurm) instead of Modal, using formulate_dev.slurm's
# resolve_endpoint() polling against logs/endpoints/<port>.url so a
# preempted-and-requeued server doesn't leave the client pointed at a dead
# node.
#
# GROUP = task_id / 5, SEED = SEEDS[task_id % 5]:
#   0  E1F  medcalc_tool_program_solve --program-formula-given   formula given, variables extracted
#   1  E1E  medcalc_tool_program_solve --program-entities-given  formula recalled, variables given
#
#   FAMILY=qwen    MODEL=Qwen/Qwen2.5-7B-Instruct            PORTS="8001" sbatch --array=0-9%6 slurm/formula_variable_decomp_orcd.slurm
#   FAMILY=qwen32b MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ       PORTS="8011" sbatch --array=0-9%6 slurm/formula_variable_decomp_orcd.slurm
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"
mkdir -p logs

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
OUTPUT_BASE="${OUTPUT_BASE:-output/experiments/medcalc_bench_decomp_ladder_${FAMILY}}"

resolve_endpoint () {
  if [ -n "${BASE_URL:-}" ] && curl -sf --max-time 10 "${BASE_URL}/models" >/dev/null 2>&1; then
    echo "${BASE_URL}"; return 0
  fi
  for p in ${PORTS:-}; do
    f="${REPO_ROOT}/logs/endpoints/${p}.url"
    [ -f "${f}" ] || continue
    u=$(cat "${f}" 2>/dev/null)
    [ -n "${u}" ] && curl -sf --max-time 10 "${u}/models" >/dev/null 2>&1 && { echo "${u}"; return 0; }
  done
  return 1
}

ENDPOINT_WAIT_SECONDS="${ENDPOINT_WAIT_SECONDS:-1800}"
deadline=$(( $(date +%s) + ENDPOINT_WAIT_SECONDS ))
until url=$(resolve_endpoint); do
  [ "$(date +%s)" -ge "${deadline}" ] && { echo "no vLLM endpoint answered within ${ENDPOINT_WAIT_SECONDS}s (ports: ${PORTS:-none}, BASE_URL: ${BASE_URL:-unset})"; exit 1; }
  sleep 30
done
export OPENAI_COMPATIBLE_BASE_URL="${url}"
echo "USING ENDPOINT ${OPENAI_COMPATIBLE_BASE_URL}"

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
