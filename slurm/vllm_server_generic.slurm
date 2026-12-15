#!/bin/bash
#SBATCH --job-name=vllm_server
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --output=logs/vllm_%j.out
#SBATCH --error=logs/vllm_%j.err

# Generic single-model vLLM server for the A6 (Formulate-Solve) 4-family
# scale-up, parameterized like sebasmos's slurm/vllm_server.slurm on
# feat/formulate-solve-arm (same MODEL/PORT env vars, same endpoint-file
# publishing so formulate_solve_ladder_myenv.slurm can find it), but using
# this session's already-proven .venv-vllm (module load cuda/13.0.1 +
# FlashInfer disabled) instead of provisioning the medcalc-vllm conda env
# fresh -- lower risk for a multi-hour, multi-model campaign already in
# flight today.
#
#   MODEL=mistralai/Mistral-7B-Instruct-v0.3 PORT=8001 sbatch slurm/vllm_server_generic.slurm
#
# TP (default 1) and VLLM_EXTRA_ARGS pass straight to vllm serve, for a
# multi-GPU or quantized checkpoint -- request the matching --gres, e.g.
#   TP=2 MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ VLLM_EXTRA_ARGS="--quantization awq" \
#     PORT=8011 sbatch --gres=gpu:l40s:2 slurm/vllm_server_generic.slurm

set -euo pipefail

ROOT_DIR="/path/to/repo"
EVAL_DIR="$ROOT_DIR/gpt_and_med_lm_evaluation"
MODEL="${MODEL:?set MODEL to a HuggingFace model id}"
PORT="${PORT:?set PORT}"
TP="${TP:-1}"

cd "$EVAL_DIR"

set +u
module load cuda/13.0.1
set -u

source .venv-vllm/bin/activate

export CPATH="/path/to/miniforge/pkgs/python-3.12.3-hab00c5b_0_cpython/include/python3.12:${CPATH:-}"
export VLLM_USE_FLASHINFER_SAMPLER=0
# Hardcoded, not inherited from the submission env: a SLURM requeue (preemption)
# re-runs this script, and the worker-init "CUDA unknown error" (TP>1 fork bug)
# recurred on a requeue even though VLLM_WORKER_MULTIPROC_METHOD=spawn was passed
# at the original sbatch call -- requeue doesn't reliably reapply it.
export VLLM_WORKER_MULTIPROC_METHOD=spawn

mkdir -p "$ROOT_DIR/logs/endpoints"
ENDPOINT_FILE="$ROOT_DIR/logs/endpoints/${PORT}.url"
echo "http://$(hostname):${PORT}/v1" > "$ENDPOINT_FILE"

# Provenance sidecars (#22): the eval client runs in a separate venv/process
# (often a different node) and can never see vllm's own version or resolve
# the model's HF revision itself, so this server publishes both next to the
# endpoint file. A resolution failure writes an empty file rather than
# killing the server.
VLLM_VERSION_FILE="$ROOT_DIR/logs/endpoints/${PORT}.vllm_version"
python -c "from importlib.metadata import version; print(version('vllm'))" > "$VLLM_VERSION_FILE" 2>/dev/null || : > "$VLLM_VERSION_FILE"
REVISION_FILE="$ROOT_DIR/logs/endpoints/${PORT}.checkpoint_revision"
python -c "
from huggingface_hub import HfApi
try:
    print(HfApi().model_info('$MODEL').sha)
except Exception:
    print('', end='')
" > "$REVISION_FILE" 2>/dev/null || : > "$REVISION_FILE"

trap 'rm -f "$ENDPOINT_FILE" "$VLLM_VERSION_FILE" "$REVISION_FILE"' EXIT

echo "SERVE_URL=http://$(hostname):${PORT}/v1"
echo "MODEL=${MODEL}"
echo "SLURM_JOB_ID=$SLURM_JOB_ID  NODE=$(hostname)"

vllm serve "$MODEL" \
  --port "$PORT" \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --tensor-parallel-size "$TP" \
  --enforce-eager \
  ${VLLM_EXTRA_ARGS:-}
