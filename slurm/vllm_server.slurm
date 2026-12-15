#!/bin/bash
#SBATCH --job-name=vllm_server
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/vllm_%j.out

# Serve one open-weights model over an OpenAI-compatible endpoint, for any
# --provider openai_compatible run. The evaluation job connects to it through
# OPENAI_COMPATIBLE_BASE_URL, so start this first, read the host from the log,
# and pass that host to the evaluation job.
#
#   MODEL=Qwen/Qwen2.5-7B-Instruct PORT=8001 sbatch slurm/vllm_server.slurm
#   # then, from the log line "SERVE_URL=http://<node>:<port>/v1":
#   FAMILY=qwen MODEL=Qwen/Qwen2.5-7B-Instruct PROVIDER=openai_compatible \
#     BASE_URL=http://<node>:<port>/v1 sbatch slurm/formulate_solve_ladder.slurm
#
# Partition and GPU follow the published ladders exactly. Those runs served
# from mit_preemptable on a single l40s: Qwen from node2902:8000, Phi-3.5 from
# node2644:8002, both gpu:l40s:4 nodes in that partition. One 48GB l40s holds
# any of the three 7B-class models with room to spare, so this asks for one.
#
# Two rules this file exists to encode:
#   * mit_normal is the CPU partition and has no GPUs at all. GPU partitions
#     are mit_preemptable (our cap: 4 GPUs) and mit_normal_gpu (cap: 2). An
#     earlier version of this script asked mit_normal for a GPU and could
#     never have been scheduled.
#   * Never write a bare --gres=gpu:1. Name the type. On mit_normal_gpu an
#     unnamed request lands on whatever is free, and that partition is mostly
#     l40s; on mit_preemptable it can land on a contended h200.
#
# mit_preemptable can preempt this job. That is what the published runs used
# and it is the larger allocation, but if a 12-hour serve must not be
# interrupted, switch to:
#   #SBATCH --partition=mit_normal_gpu
#   #SBATCH --gres=gpu:h200:1
# and remember mit_normal_gpu caps at 2 GPUs, against 4 on mit_preemptable.
#
# Models used by the existing ladders:
#   Qwen/Qwen2.5-7B-Instruct
#   mistralai/Mistral-7B-Instruct-v0.3
#   microsoft/Phi-3.5-mini-instruct   (native Phi3ForCausalLM path,
#                                      do NOT pass --trust-remote-code:
#                                      it stalls after downloading
#                                      configuration_phi3.py, see PR #86)

set -euo pipefail

# SLURM copies the batch script into its spool directory before running it, so
# "$0" is /var/spool/... and not the path that was submitted. Resolving the
# repository from it lands outside the checkout and the first mkdir fails with
# "Permission denied". SLURM_SUBMIT_DIR is the directory sbatch was called
# from, which is the repository root by convention here.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}}"
cd "$REPO_ROOT"
mkdir -p logs

MODEL="${MODEL:?set MODEL to a HuggingFace model id}"
# TP splits a model over several GPUs on one node (a 32B model in bf16 needs
# two l40s). Submit with the matching count, e.g.
#   TP=2 MODEL=Qwen/Qwen2.5-32B-Instruct PORT=8011 sbatch --gres=gpu:l40s:2 slurm/vllm_server.slurm
# VLLM_EXTRA_ARGS passes anything else through, e.g. "--quantization awq".
PORT="${PORT:-8001}"
VLLM_ENV="${VLLM_ENV:-medcalc-vllm}"

# vLLM lives in its own environment; the login shell's python does not have it.
# Without this the job dies on "No module named vllm" after the GPU is already
# allocated, which wastes the allocation and reads like a model failure.
module load miniforge/23.11.0-0
source activate "${VLLM_ENV}"
# The compute nodes ship libstdc++.so.6.0.25, which has no CXXABI_1.3.15, and
# the environment's libicui18n needs it. Without the env's own lib directory
# ahead of /lib64 the loader picks the system copy and vLLM dies importing
# sqlite3. The login node hides this: its libstdc++ is new enough.
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
python -c "import vllm" || { echo "vllm missing from env ${VLLM_ENV}"; exit 1; }

# vLLM's CUDA kernels JIT-compile at engine start and need nvcc. These nodes
# have no CUDA toolkit at /usr/local/cuda, so the engine dies with
# "Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist".
# The wheel ships its own toolkit under site-packages; point CUDA_HOME at it.
_cuda_dir=$(python - <<'PYEOF'
import os, site
roots = list(site.getsitepackages())
for d in ("cu13", "cu12"):
    for r in roots:
        c = os.path.join(r, "nvidia", d)
        if os.path.exists(os.path.join(c, "bin", "nvcc")):
            print(c)
            raise SystemExit
print("")
PYEOF
)
if [ -n "${_cuda_dir}" ]; then
  export CUDA_HOME="${_cuda_dir}"
  export PATH="${CUDA_HOME}/bin:${PATH}"
  echo "CUDA_HOME=${CUDA_HOME}"
else
  echo "warning: no bundled nvcc found; engine start may fail" >&2
fi

# Point HF_HOME at a large filesystem before the server starts. Left unset it
# caches weights under ~/.cache, and a 7B checkpoint is enough to run a home
# quota out on a cluster. Any token already stored there is picked up; none of
# these models is gated, so a token is optional.
if [ -z "${HF_HOME:-}" ]; then
  echo "warning: HF_HOME unset, weights will cache under \$HOME" >&2
fi

# Publish the live endpoint so client jobs can find this server after it moves.
# On mit_preemptable a server is preempted and requeued onto a different node,
# which makes any BASE_URL baked into a client array stale. The file is removed
# on exit so a stale URL never outlives the process that served it.
mkdir -p logs/endpoints
ENDPOINT_FILE="$(pwd)/logs/endpoints/${PORT}.url"
echo "http://$(hostname):${PORT}/v1" > "${ENDPOINT_FILE}"
trap 'rm -f "${ENDPOINT_FILE}"' EXIT

# FlashInfer JIT-compiles its sampling kernels with ninja and nvcc at engine
# start, and that compile fails on these nodes: the system host compiler is too
# old for the headers the wheel ships, so the engine dies after the weights are
# already loaded and the CUDA graphs captured. Neither kernel is needed here.
# Use the native sampler and the FlashAttention backend instead, which need no
# compilation. Set VLLM_USE_FLASHINFER_SAMPLER=1 to opt back in on a node with
# a working toolchain.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"

echo "SERVE_URL=http://$(hostname):${PORT}/v1"
echo "MODEL=${MODEL}"
echo "NODE=$(hostname) PARTITION=${SLURM_JOB_PARTITION:-unset} GRES=${SLURM_JOB_GRES:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python -m vllm.entrypoints.openai.api_server \
  --model "${MODEL}" \
  --served-model-name "${MODEL}" \
  --port "${PORT}" \
  --dtype auto \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --tensor-parallel-size "${TP:-1}" \
  ${VLLM_EXTRA_ARGS:-}
