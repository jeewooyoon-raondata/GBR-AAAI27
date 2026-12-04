#!/bin/bash
# PAPER: Infrastructure — vLLM Qwen2.5-14B-Instruct-AWQ server (backbone for all LLM methods)
# Serve Qwen2.5-14B-Instruct-AWQ on one GPU. Usage: serve_14b.sh <GPU_ID> <PORT> [UTIL] [MAXLEN]
GPU=$1; PORT=$2; UTIL=${3:-0.85}; MAXLEN=${4:-8192}
export VLLM_USE_FLASHINFER_SAMPLER=0    # no nvcc -> avoid FlashInfer JIT sampler compile
export CUDA_VISIBLE_DEVICES=$GPU
exec vllm serve Qwen/Qwen2.5-14B-Instruct-AWQ \
  --port "$PORT" \
  --max-model-len "$MAXLEN" \
  --gpu-memory-utilization "$UTIL" \
  --enforce-eager
