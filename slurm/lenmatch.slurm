#!/bin/bash
#SBATCH --job-name=lenmatch
#SBATCH --partition=mit_normal
#SBATCH --array=0-9
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/lenmatch_%A_%a.out
#
# Issue #30: the length-matched baselines on the open-weights families.
# Tasks 0-4: zero_shot_cot, full 250-word note, no exemplar (Family A, primary).
# Tasks 5-9: one_shot_cot with --one-shot-case-words 250 (#99), exemplar held fixed.
# Seeds 42-46, all 1,100 test cases, --max-tokens 4096, --icl-seed $SEED as every
# archived one-shot grid was launched. Output root is the isolated tree #30 mandates.
#
#   FAMILY=qwen MODEL=Qwen/Qwen2.5-7B-Instruct PORTS="8021" sbatch slurm/lenmatch.slurm
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"
mkdir -p logs
module load miniforge/23.11.0-0
source activate "${CLIENT_ENV:-medcalc-vllm}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
FAMILY="${FAMILY:?set FAMILY (qwen, mistral, qwen32b, phi35)}"
MODEL="${MODEL:?set MODEL to the model id}"
OUTPUT_BASE="${OUTPUT_BASE:-output/experiments/medcalc_bench_lenmatch_${FAMILY}}"
SEEDS=(42 43 44 45 46)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 5))]}
GROUP=$((SLURM_ARRAY_TASK_ID / 5))
case ${GROUP} in
  0) METHOD=zero_shot_cot; EXTRA=() ;;
  1) METHOD=one_shot_cot;  EXTRA=(--one-shot-case-words 250 --icl-seed "${SEED}") ;;
esac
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
ENDPOINT_WAIT_SECONDS="${ENDPOINT_WAIT_SECONDS:-2400}"
deadline=$(( $(date +%s) + ENDPOINT_WAIT_SECONDS ))
until url=$(resolve_endpoint); do
  [ "$(date +%s)" -ge "${deadline}" ] && { echo "no vLLM endpoint answered within ${ENDPOINT_WAIT_SECONDS}s (ports: ${PORTS:-none}, BASE_URL: ${BASE_URL:-unset})"; exit 1; }
  sleep 30
done
export OPENAI_COMPATIBLE_BASE_URL="${url}"
export OPENAI_COMPATIBLE_MODEL="${MODEL}"
export OPENAI_COMPATIBLE_API_KEY="${OPENAI_COMPATIBLE_API_KEY:-dummy}"
echo "USING ENDPOINT ${OPENAI_COMPATIBLE_BASE_URL}"
echo "TASK=${SLURM_ARRAY_TASK_ID} FAMILY=${FAMILY} METHOD=${METHOD} SEED=${SEED} EXTRA=${EXTRA[*]:-}"
python run_medcalc_bench_free_text.py \
  --provider openai_compatible \
  --model "${MODEL}" \
  --method "${METHOD}" \
  --seed "${SEED}" \
  --split test \
  --sample-size 0 \
  --n-batches 1 \
  --max-case-words 250 \
  --max-tokens 4096 \
  --retry-attempts 3 \
  --retry-delay 60 \
  --api-delay 1 \
  --output-root "${OUTPUT_BASE}" \
  "${EXTRA[@]}"
