#!/bin/bash
#SBATCH --job-name=cf_arms
#SBATCH --partition=mit_normal
#SBATCH --array=0-29
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/cf_arms_%A_%a.out
#
# Issue #41, task/COUNTERFACTUAL_PREREGISTRATION.md. One model per submission, against a server from
# slurm/vllm_server.slurm found through logs/endpoints/<port>.url. Task t: SEED = 42 + t % 5,
# ARM = (A1, A3, E4)[(t / 5) % 3], VARIANT = (original, edited)[t / 15].
#
#   FAMILY=qwen MODEL=Qwen/Qwen2.5-7B-Instruct PORTS=8301 CLIENT_VENV_PATH=<venv> sbatch slurm/counterfactual_arms.slurm
#
# Also runs outside sbatch (for example as srun --overlap steps inside the server job): set
# SLURM_ARRAY_TASK_ID and REPO_ROOT. Every flag is copied from the committed ladder manifests for that
# arm; only --dataset and --output-root differ.
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"; mkdir -p logs
source "${CLIENT_VENV_PATH:?set CLIENT_VENV_PATH}/bin/activate"
export HF_HOME="/tmp/hf_home_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID}"; mkdir -p "$HF_HOME"
FAMILY="${FAMILY:?}"; MODEL="${MODEL:?}"; PORTS="${PORTS:?}"
ENDPOINT_DIR="${ENDPOINT_DIR:-$REPO_ROOT/logs/endpoints}"
T=${SLURM_ARRAY_TASK_ID}; SEED=$((42 + T % 5)); ARMS=(A1 A3 E4); ARM=${ARMS[$(((T / 5) % 3))]}; VARIANTS=(original edited); VARIANT=${VARIANTS[$((T / 15))]}
DATASET="datasets/medcalc_counterfactual_v130/${VARIANT}"
OUT="output/experiments/medcalc_counterfactual_v130_${FAMILY}/${VARIANT}/${ARM}"
case ${ARM} in
  A1) METHOD=one_shot_cot;               EXTRA=(--entity-mode none --max-case-words 250 --max-tokens 4096 --icl-seed "${SEED}") ;;
  A3) METHOD=medcalc_open_book;          EXTRA=(--entity-mode gold --max-case-words 0 --max-tokens 4096) ;;
  E4) METHOD=medcalc_tool_program_solve; EXTRA=(--entity-mode gold --program-open-book --tool-program-max-tokens 2048) ;;
esac
if compgen -G "${OUT}/test/*/*/*/*/all/results_*_s${SEED}.csv" >/dev/null; then echo "SKIP: ${OUT} seed ${SEED} done"; exit 0; fi
# The endpoint file is re-read on every attempt and accepted only if the server lists ${MODEL}, so a
# replaced server (new node, same port file) is picked up and a wrong model is never used. A failed
# run resumes from its checkpoint, up to MAX_RESUMES times (#239 review, minor point).
resolve () { for p in ${PORTS}; do f="${ENDPOINT_DIR}/${p}.url"; [ -f "$f" ] || continue; u=$(cat "$f")
  curl -sf --max-time 10 "$u/models" 2>/dev/null | grep -qF "\"${MODEL}\"" && { echo "$u"; return 0; }; done; return 1; }
wait_endpoint () { local deadline=$(( $(date +%s) + ${ENDPOINT_WAIT_SECONDS:-3600} ))
  until url=$(resolve); do [ "$(date +%s)" -ge "$deadline" ] && { echo "no endpoint serving ${MODEL}"; return 1; }; sleep 30; done; }
attempt=0
while :; do
  wait_endpoint || exit 1
  export OPENAI_COMPATIBLE_BASE_URL="$url"
  echo "TASK=${T} FAMILY=${FAMILY} ARM=${ARM} VARIANT=${VARIANT} SEED=${SEED} ENDPOINT=${url} ATTEMPT=${attempt}"
  if python run_medcalc_bench_free_text.py --provider openai_compatible --model "${MODEL}" --method "${METHOD}" \
      --dataset "${DATASET}" --split test --sample-size 0 --calculator-subset all --n-batches 1 --seed "${SEED}" \
      --retry-attempts 3 --retry-delay 60 --api-delay 1 --output-root "${OUT}" "${EXTRA[@]}" ${COMMON_ARGS:-}; then
    break
  fi
  attempt=$((attempt + 1)); [ "$attempt" -gt "${MAX_RESUMES:-3}" ] && { echo "FAILED after ${attempt} attempts"; exit 1; }
  echo "runner failed; re-resolving endpoint and resuming from checkpoint"; sleep 60
done
echo "Done: ${ARM} ${VARIANT} seed ${SEED}"
