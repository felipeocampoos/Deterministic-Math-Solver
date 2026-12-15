#!/bin/bash
#SBATCH --job-name=testb
#SBATCH --partition=mit_normal
#SBATCH --array=0-14
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/testb_%A_%a.out
#
# Issue #32: Test-B, the committed stratified sample of the train split (datasets/testb/testb_ids.csv,
# 20 note-disjoint cases per calculator, 1,096 cases; analysis/testb_sample.py), run with the three
# main arms and five seeds under the committed MedCalc-Bench arm flags (slurm/qwencoder_ladder.slurm).
# --split train with --case-ids-file keeps exactly the committed ids; results land in a
# testb_ids_all leaf next to the test set's `all`, inside the same family tree, so paired_gap pairs
# them by id without touching the published runs.
#
# GROUP = task_id / 5 (0 A3, 1 E4, 2 E1), SEED = SEEDS[task_id % 5]. CPU/API-bound; the model is
# served by slurm/vllm_server_generic.slurm and found through logs/endpoints/<port>.url.
#
#   FAMILY=qwen    MODEL=Qwen/Qwen2.5-7B-Instruct      PORTS=8101 sbatch slurm/testb.slurm
#   FAMILY=qwen32b MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ PORTS=8111 sbatch slurm/testb.slurm
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"
mkdir -p logs
CLIENT_VENV_PATH="${CLIENT_VENV_PATH:?set CLIENT_VENV_PATH to a client venv}"
source "${CLIENT_VENV_PATH}/bin/activate"
export HF_HOME="/tmp/hf_home_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$HF_HOME"
CASE_IDS="${CASE_IDS:-datasets/testb/testb_ids.csv}"
[ -f "${CASE_IDS}" ] || { echo "no ${CASE_IDS}"; exit 1; }
FAMILY="${FAMILY:?set FAMILY (qwen, qwen32b, qwencoder, ...)}"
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
  2) ARM=E1; METHOD=medcalc_tool_program_solve; EXTRA=(--max-case-words 250 --tool-extraction-max-case-words 0 --tool-program-max-tokens 1024) ;;
  *) echo "unknown group ${GROUP} (task ${SLURM_ARRAY_TASK_ID})"; exit 1 ;;
esac
LEAF="$(basename "${CASE_IDS}" .csv)_all"
RESULTS_DIR="${OUTPUT_BASE}/${ARM}/train/openai_compatible/free_text/${METHOD}/${MODEL//\//_}/${LEAF}"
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
echo "TASK=${SLURM_ARRAY_TASK_ID} FAMILY=${FAMILY} GROUP=${GROUP} ARM=${ARM} METHOD=${METHOD} SEED=${SEED} MODEL=${MODEL} CASE_IDS=${CASE_IDS}"
python run_medcalc_bench_free_text.py \
  --provider openai_compatible \
  --model "${MODEL}" \
  --method "${METHOD}" \
  --seed "${SEED}" \
  --split train \
  --case-ids-file "${CASE_IDS}" \
  --sample-size 0 \
  --calculator-subset all \
  --n-batches 1 \
  --retry-attempts 3 \
  --retry-delay 60 \
  --api-delay 1 \
  --output-root "${OUTPUT_BASE}/${ARM}" \
  "${EXTRA[@]}"
echo "Done: arm=${ARM} seed=${SEED}"
