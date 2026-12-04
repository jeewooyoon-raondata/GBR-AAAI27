#!/bin/bash
# PAPER: Tables 3/13 (MultiHop-RAG) — proprag suite
# proprag MultiHopRAG suite_qa (crashed in main due to a naming bug -> re-run separately).
# Uses no-prefix files (top50_multihoprag, gb_multihoprag_1000). Runs after waiting for the main graph driver to exit.
set -u
V=python; R=./results; N=2255
export HF_HOME=./.hf_home; unset LD_LIBRARY_PATH
cd "$(dirname "$0")/.."; export PYTHONPATH=.; mkdir -p $R/perq

echo "### $(date) waiting for main graph driver to exit (avoid GPU conflict)"
while pgrep -f "run_mhrag_graph.sh" >/dev/null 2>&1; do sleep 60; done
echo "### $(date) confirmed main exit"

echo "### $(date) start server (GPU0:8001, awq)"
fuser -k 8001/tcp 2>/dev/null; sleep 3
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 $V -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-14B-Instruct-AWQ --port 8001 --max-model-len 8192 \
  --quantization awq --gpu-memory-utilization 0.80 --enforce-eager > $R/serve_ppmh.log 2>&1 &
SERVER_PID=$!
for i in $(seq 1 80); do curl -s --max-time 2 http://localhost:8001/v1/models 2>/dev/null|grep -q Qwen && { echo "### READY"; break; }; sleep 3; done
curl -s --max-time 3 http://localhost:8001/v1/models|grep -q Qwen || { echo "### SERVER FAIL"; kill -9 $SERVER_PID 2>/dev/null; exit 1; }

echo "### $(date) suite_qa proprag/multihoprag (no prefix)"
CUDA_VISIBLE_DEVICES=0 $V -u scripts/suite_qa.py proprag multihoprag multihoprag multihoprag http://localhost:8001/v1 $N $R/perq/suite_proprag_multihoprag.json 5 1

echo "### $(date) shutdown -- stop this script's vLLM server"
kill -9 $SERVER_PID 2>/dev/null; pkill -9 -P $SERVER_PID 2>/dev/null; fuser -k 8001/tcp 2>/dev/null
echo "### ALLDONE $(date)"
