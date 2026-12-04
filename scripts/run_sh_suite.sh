#!/bin/bash
# PAPER: Table 10 (single-hop nq/popqa, theta=0 -> GB-core)
# Single-hop (nq/popqa) suite_qa single-source run: base/bge/RankGPT/SetR-ZS/GBR(=GB-core, degcap=0).
# proprag pool, per-query dumps -> results/perq/. Cleanup targets only this script's vLLM server (port 8001).
set -u
V=python; R=./results
export HF_HOME=./.hf_home; unset LD_LIBRARY_PATH
cd "$(dirname "$0")/.."; export PYTHONPATH=.
mkdir -p $R/perq
echo "### $(date) start server (GPU0:8001, awq)"
fuser -k 8001/tcp 2>/dev/null; sleep 2
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 $V -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-14B-Instruct-AWQ --port 8001 --max-model-len 8192 \
  --quantization awq --gpu-memory-utilization 0.80 --enforce-eager > $R/serve_shsuite.log 2>&1 &
SERVER_PID=$!
for i in $(seq 1 80); do curl -s --max-time 2 http://localhost:8001/v1/models 2>/dev/null|grep -q Qwen && { echo "### READY"; break; }; sleep 3; done
curl -s --max-time 3 http://localhost:8001/v1/models|grep -q Qwen || { echo "### SERVER FAIL"; kill -9 $SERVER_PID 2>/dev/null; exit 1; }

# single-hop: resolve OFF => degcap=0 (gate 1<=df<=0 never true => GBR=GB-core)
for bc in "nq nq_rear nq_rear" "popqa popqa popqa"; do
  set -- $bc
  out=$R/perq/suite_proprag_$1.json
  [ -f "${out%.json}_perq.jsonl" ] && { echo "### $1 perq already exists, skip"; continue; }
  echo "### $(date) sh-suite: proprag / $1 (degcap=0)"
  CUDA_VISIBLE_DEVICES=0 $V -u scripts/suite_qa.py proprag "$1" "$2" "$3" http://localhost:8001/v1 1000 "$out" 0 0
done

echo "### $(date) shutdown -- stop this script's vLLM server"
kill -9 $SERVER_PID 2>/dev/null; pkill -9 -P $SERVER_PID 2>/dev/null; fuser -k 8001/tcp 2>/dev/null
echo "### ALLDONE $(date)"
