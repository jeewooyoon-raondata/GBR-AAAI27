#!/bin/bash
# PAPER: Table 5 (aux) — proprag chaining ablation (abl_*.json)
# Chaining ablation (no_chain/chain/resolve), proprag 3 multi-hop. Run after sweep completes.
# Cleanup targets only this script's vLLM server (port 8001).
set -u
V=python; R=./results
export HF_HOME=./.hf_home; unset LD_LIBRARY_PATH
cd "$(dirname "$0")/.."; export PYTHONPATH=.

echo "### $(date) wait for sweep to finish (avoid GPU0 conflict)"
while pgrep -f "run_retriever_sweep.sh" >/dev/null 2>&1; do sleep 30; done
echo "### $(date) sweep finish confirmed"

echo "### $(date) start server (GPU0:8001, awq)"
fuser -k 8001/tcp 2>/dev/null; sleep 2
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 $V -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-14B-Instruct-AWQ --port 8001 --max-model-len 8192 \
  --quantization awq --gpu-memory-utilization 0.85 --enforce-eager > $R/serve_abl.log 2>&1 &
SERVER_PID=$!
for i in $(seq 1 80); do curl -s --max-time 2 http://localhost:8001/v1/models 2>/dev/null|grep -q Qwen && { echo "### READY"; break; }; sleep 3; done
curl -s --max-time 3 http://localhost:8001/v1/models|grep -q Qwen || { echo "### SERVER FAIL"; kill -9 $SERVER_PID 2>/dev/null; exit 1; }

for bc in "musique musique" "hotpot hotpotqa" "2wiki 2wikimultihopqa"; do
  set -- $bc
  echo "### $(date) ablation: $1"
  CUDA_VISIBLE_DEVICES="" $V -u scripts/chaining_ablation_qa.py "$1" "$2" "$2" http://localhost:8001/v1 1000 $R/abl_$1.json
done

echo "### $(date) shutdown — stop this script's vLLM server"
kill -9 $SERVER_PID 2>/dev/null; pkill -9 -P $SERVER_PID 2>/dev/null; fuser -k 8001/tcp 2>/dev/null
echo "### ALLDONE $(date)"
