#!/bin/bash
#SBATCH --job-name=formulate_solve
#SBATCH --partition=mit_normal
#SBATCH --array=0-9
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/formulate_solve_%A_%a.out

# Formulate-Solve arm (medcalc_tool_formulate_solve) on one model family.
# Array of 10 tasks = 5 seeds x 2 note budgets, so a family gets both the
# uncapped run (matches the primary A5) and the 250-word run (matches
# A5_250word_ablation) in one submission.
#
# One CPU is deliberate. This job is API-bound, so it spends its life waiting
# on HTTP, and the mit_normal QOS caps a user at 96 CPUs in total. At the old 4
# CPUs per task that ceiling allowed only 24 concurrent tasks, which was the
# real throughput limit of the whole campaign: the vLLM servers were reporting
# "Waiting: 0 reqs" the entire time, so they had idle capacity while the client
# side could not open more connections. At 1 CPU the same allowance runs 96.
#
# This job is API-bound and holds no GPU: it talks to the vLLM server started
# by slurm/vllm_server.slurm, or to the OpenAI API for the nano family. That is
# why it sits on mit_normal, the CPU partition, and why it does not count
# against the 6-GPU allocation. Start the server first, read its node and port
# out of its log, and pass that as BASE_URL.
#
# Required environment:
#   FAMILY     short tag used in the output root, e.g. nano, qwen, mistral, phi35
#   MODEL      model id, e.g. gpt-4.1-nano or mistralai/Mistral-7B-Instruct-v0.3
#   PROVIDER   openai or openai_compatible
#   BASE_URL   vLLM server URL for openai_compatible, e.g. http://node4404:8001/v1
#
# Optional:
#   CLIENT_ENV conda env carrying datasets/openai, default medcalc-vllm
#
# Output lands beside the existing arms of the same family:
#   nano:    output/experiments/medcalc_bench_ladder/{A6,A6_250word_ablation}/
#   others:  output/experiments/medcalc_bench_decomp_ladder_${FAMILY}/{A6,A6_250word_ablation}/
# following the A5 / A5_250word_ablation convention. Set OUTPUT_BASE to
# override either.
#
# One submission per family:
#   FAMILY=nano    MODEL=gpt-4.1-nano                         PROVIDER=openai            sbatch slurm/formulate_solve_ladder.slurm
#   FAMILY=qwen    MODEL=Qwen/Qwen2.5-7B-Instruct             PROVIDER=openai_compatible BASE_URL=http://<node>:<port>/v1 sbatch slurm/formulate_solve_ladder.slurm
#   FAMILY=mistral MODEL=mistralai/Mistral-7B-Instruct-v0.3   PROVIDER=openai_compatible BASE_URL=http://<node>:<port>/v1 sbatch slurm/formulate_solve_ladder.slurm
#   FAMILY=phi35   MODEL=microsoft/Phi-3.5-mini-instruct      PROVIDER=openai_compatible BASE_URL=http://<node>:<port>/v1 sbatch slurm/formulate_solve_ladder.slurm

set -euo pipefail

# "$0" is SLURM's spool copy, not the submitted path; see vllm_server.slurm.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT/gpt_and_med_lm_evaluation"
mkdir -p logs

# Activate explicitly. A bare `python` on a compute node is the system 3.6,
# which has no datasets and no openai, so every array task would die on import
# after the queue had already spent its wait.
module load miniforge/23.11.0-0
source activate "${CLIENT_ENV:-medcalc-vllm}"
# See vllm_server.slurm: the compute nodes' libstdc++ predates CXXABI_1.3.15,
# so the environment's own lib directory must come first on the loader path.
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
[ -z "${HF_HOME:-}" ] && echo "warning: HF_HOME unset, dataset caches under \$HOME" >&2

FAMILY="${FAMILY:?set FAMILY (nano, qwen, mistral, phi35)}"
MODEL="${MODEL:?set MODEL to the model id}"
PROVIDER="${PROVIDER:?set PROVIDER to openai or openai_compatible}"
if [ "${FAMILY}" = "nano" ]; then
  DEFAULT_BASE="output/experiments/medcalc_bench_ladder"
else
  DEFAULT_BASE="output/experiments/medcalc_bench_decomp_ladder_${FAMILY}"
fi
OUTPUT_BASE="${OUTPUT_BASE:-$DEFAULT_BASE}"

SEEDS=(42 43 44 45 46)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 5))]}
if [ $((SLURM_ARRAY_TASK_ID / 5)) -eq 0 ]; then
  ARM=A6; WORDS=0
else
  ARM=A6_250word_ablation; WORDS=250
fi

# Resolve a live endpoint rather than trusting one URL. A server on
# mit_preemptable is preempted and requeued onto a different node, so a
# BASE_URL fixed at submission time goes stale mid-array. PORTS lists this
# family's candidate ports; each running server publishes its own URL under
# logs/endpoints/<port>.url and removes it on exit.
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

if [ "${PROVIDER}" = "openai_compatible" ]; then
  # Wait through a requeue rather than dying instantly; a preempted server
  # takes a few minutes to come back on a new node.
  ENDPOINT_WAIT_SECONDS="${ENDPOINT_WAIT_SECONDS:-1800}"
  deadline=$(( $(date +%s) + ENDPOINT_WAIT_SECONDS ))
  until url=$(resolve_endpoint); do
    [ "$(date +%s)" -ge "${deadline}" ] && { echo "no vLLM endpoint answered within ${ENDPOINT_WAIT_SECONDS}s (ports: ${PORTS:-none}, BASE_URL: ${BASE_URL:-unset})"; exit 1; }
    sleep 30
  done
  export OPENAI_COMPATIBLE_BASE_URL="${url}"
  echo "USING ENDPOINT ${OPENAI_COMPATIBLE_BASE_URL}"
fi

echo "TASK=${SLURM_ARRAY_TASK_ID} FAMILY=${FAMILY} ARM=${ARM} SEED=${SEED} WORDS=${WORDS}"

python run_medcalc_bench_free_text.py \
  --provider "${PROVIDER}" \
  --model "${MODEL}" \
  --method medcalc_tool_formulate_solve \
  --seed "${SEED}" \
  --split test \
  --sample-size 0 \
  --n-batches 1 \
  --max-case-words 250 \
  --tool-extraction-max-case-words "${WORDS}" \
  --tool-formulate-max-tokens 768 \
  --retry-attempts 3 \
  --retry-delay 60 \
  --api-delay 1 \
  --output-root "${OUTPUT_BASE}/${ARM}"
