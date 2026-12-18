#!/usr/bin/env bash
# Serve the local Qwen3-VL-4B-Instruct from the vllm conda env:
# Python 3.12, PyTorch 2.8.0+cu128, vLLM 0.11.0.
set -euo pipefail

ENV_PREFIX="${KXD_VLLM_PREFIX:-/home/ubuntu/miniconda3/envs/vllm}"
MODEL="${KXD_VLLM_MODEL:-/home/ubuntu/kxd/EmbodiedSkills/models/Qwen3-VL-4B-Instruct}"
PORT="${KXD_VLLM_PORT:-8085}"
SHIM="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/vllm_shim"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${SHIM}${PYTHONPATH:+:$PYTHONPATH}"

# This laptop rejects nvidia-smi -pl, and driver 595 does not print
# "GPU Locked Clocks". The lock is visible as a graphics clock at or below
# 600 MHz. CUDA graphs are still disabled so the core cannot boost to 3090 MHz.
GRAPHICS_MHZ="$(nvidia-smi --query-gpu=clocks.gr --format=csv,noheader,nounits | awk '{print int($1)}')"
if [[ -z "${GRAPHICS_MHZ}" || "${GRAPHICS_MHZ}" -gt 600 ]]; then
  echo "核心频率还没锁在 600 MHz 以内。先执行：" >&2
  echo "  sudo nvidia-smi -pm 1" >&2
  echo "  sudo nvidia-smi -lgc 180,600" >&2
  echo "nvidia-smi 里的 Graphics 降到 600 MHz 以下后，再运行本脚本。" >&2
  exit 1
fi

exec "$ENV_PREFIX/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name Qwen3-VL-4B-Instruct \
  --host 127.0.0.1 \
  --max-model-len 8192 \
  --tensor-parallel-size 1 \
  --port "$PORT" \
  --trust-remote-code \
  --gpu-memory-utilization 0.9 \
  --enforce-eager \
  --limit-mm-per-prompt '{"image": 4, "video": 0}' \
  --api-key local-vllm
