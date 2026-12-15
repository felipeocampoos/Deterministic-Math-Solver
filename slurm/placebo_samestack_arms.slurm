#!/bin/bash
#SBATCH --job-name=pss_arms
#SBATCH --partition=mit_normal
#SBATCH --array=0-14
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/pss_arms_%A_%a.out
#
# Same-stack check for the placebo read-out (#42, #243), task/PLACEBO_SAMESTACK_CHECK.md. One model per
# submission, against a server from slurm/vllm_server.slurm found through logs/endpoints/<port>.url.
# Task t: SEED = 42 + t % 5, ARM = (no_formula, correct, sibling_wrong)[t / 5].
#
#   FAMILY=qwen MODEL=Qwen/Qwen2.5-7B-Instruct PORTS=8311 CLIENT_VENV_PATH=<venv> sbatch slurm/placebo_samestack_arms.slurm
#
# Also runs outside sbatch (srun --overlap steps inside the server job): set SLURM_ARRAY_TASK_ID and
# REPO_ROOT. Flags are those of slurm/placebo_unit.slurm (correct, sibling_wrong) and of the ladder A3b
# manifests (no_formula: same open-book method, --suppress-formula); only the output root differs.
# no_formula is written under baseline/medcalc_bench_decomp_ladder_<family>/A3b so that
# analysis/placebo_analysis.py reads it unchanged with --baseline-root.
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"; mkdir -p logs
source "${CLIENT_VENV_PATH:?set CLIENT_VENV_PATH}/bin/activate"
export HF_HOME="/tmp/hf_home_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID}"; mkdir -p "$HF_HOME"
FAMILY="${FAMILY:?}"; MODEL="${MODEL:?}"; PORTS="${PORTS:?}"
ENDPOINT_DIR="${ENDPOINT_DIR:-$REPO_ROOT/logs/endpoints}"
T=${SLURM_ARRAY_TASK_ID}; SEED=$((42 + T % 5)); ARMS=(no_formula correct sibling_wrong); ARM=${ARMS[$((T / 5))]}
BASE="output/experiments/medcalc_placebo_samestack"
case ${ARM} in
  no_formula)    OUT="${BASE}/baseline/medcalc_bench_decomp_ladder_${FAMILY}/A3b"; EXTRA=(--suppress-formula) ;;
  correct)       OUT="${BASE}/correct";       EXTRA=(--formula-mode correct --formula-mapping-seed 0) ;;
  sibling_wrong) OUT="${BASE}/sibling_wrong"; EXTRA=(--formula-mode sibling_wrong --formula-mapping-seed 0) ;;
esac
if compgen -G "${OUT}/test/*/*/*/${MODEL//\//_}/all/results_*_s${SEED}.csv" >/dev/null; then echo "SKIP: ${OUT} seed ${SEED} done"; exit 0; fi
# The endpoint file is re-read on every attempt and accepted only if the server lists ${MODEL}; a failed
# run resumes from its checkpoint, up to MAX_RESUMES times.
resolve () { for p in ${PORTS}; do f="${ENDPOINT_DIR}/${p}.url"; [ -f "$f" ] || continue; u=$(cat "$f")
  curl -sf --max-time 10 "$u/models" 2>/dev/null | grep -qF "\"${MODEL}\"" && { echo "$u"; return 0; }; done; return 1; }
wait_endpoint () { local deadline=$(( $(date +%s) + ${ENDPOINT_WAIT_SECONDS:-3600} ))
  until url=$(resolve); do [ "$(date +%s)" -ge "$deadline" ] && { echo "no endpoint serving ${MODEL}"; return 1; }; sleep 30; done; }
attempt=0
while :; do
  wait_endpoint || exit 1
  export OPENAI_COMPATIBLE_BASE_URL="$url"
  echo "TASK=${T} FAMILY=${FAMILY} ARM=${ARM} SEED=${SEED} ENDPOINT=${url} ATTEMPT=${attempt}"
  if python run_medcalc_bench_free_text.py --provider openai_compatible --model "${MODEL}" --method medcalc_open_book \
      --seed "${SEED}" --split test --sample-size 0 --calculator-subset all --n-batches 1 \
      --retry-attempts 3 --retry-delay 60 --api-delay 0 --max-case-words 250 --max-tokens 4096 \
      --output-root "${OUT}" "${EXTRA[@]}" ${COMMON_ARGS:-}; then
    break
  fi
  attempt=$((attempt + 1)); [ "$attempt" -gt "${MAX_RESUMES:-3}" ] && { echo "FAILED after ${attempt} attempts"; exit 1; }
  echo "runner failed; re-resolving endpoint and resuming from checkpoint"; sleep 60
done
echo "Done: ${ARM} seed ${SEED}"
