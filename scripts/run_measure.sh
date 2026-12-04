#!/bin/bash
# PAPER: Table 6 — token measurement (PropRAG/MuSiQue, n=150)
# Token measurement: start server -> measure_tokens (proprag/musique 150) -> stop this script's server.
set -u
V=python; R=./results
export HF_HOME=./.hf_home; unset LD_LIBRARY_PATH
cd "$(dirname "$0")/.."; export PYTHONPATH=.
echo "### $(date) start server (GPU0:8001, awq)"
fuser -k 8001/tcp 2>/dev/null; sleep 2
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 $V -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-14B-Instruct-AWQ --port 8001 --max-model-len 8192 \
  --quantization awq --gpu-memory-utilization 0.80 --enforce-eager > $R/serve_measure.log 2>&1 &
SERVER_PID=$!
for i in $(seq 1 80); do curl -s --max-time 2 http://localhost:8001/v1/models 2>/dev/null|grep -q Qwen && { echo "### READY"; break; }; sleep 3; done
curl -s --max-time 3 http://localhost:8001/v1/models|grep -q Qwen || { echo "### SERVER FAIL"; kill -9 $SERVER_PID 2>/dev/null; exit 1; }
$V -u scripts/measure_tokens.py proprag musique musique http://localhost:8001/v1 150 2>&1 | tee /dev/stderr | grep -v "^  \.\.\." > $R/TOKENS.txt
echo "### $(date) cleanup"
kill -9 $SERVER_PID 2>/dev/null; pkill -9 -P $SERVER_PID 2>/dev/null; fuser -k 8001/tcp 2>/dev/null
echo "### ALLDONE $(date)"
