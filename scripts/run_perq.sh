#!/bin/bash
# PAPER: Table 4 (main) — 4 retrievers x 3 multihop + dense ablation; produces suite_*_perq
# Re-run per-query dumps: suite (4 retrievers x 3 multihop) + dense ablation. -> results/perq/
# Gathers data for significance (bootstrap) + coverage/Hit@k + invisible-gold analysis. proprag included = fully matched conditions.
# Cleanup targets only this script's vLLM server (port 8001).
set -u
V=python; R=./results
export HF_HOME=./.hf_home; unset LD_LIBRARY_PATH
cd "$(dirname "$0")/.."; export PYTHONPATH=.
mkdir -p $R/perq

echo "### $(date) start server (GPU0:8001, awq)"
fuser -k 8001/tcp 2>/dev/null; sleep 2
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 $V -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-14B-Instruct-AWQ --port 8001 --max-model-len 8192 \
  --quantization awq --gpu-memory-utilization 0.80 --enforce-eager > $R/serve_perq.log 2>&1 &
SERVER_PID=$!
for i in $(seq 1 80); do curl -s --max-time 2 http://localhost:8001/v1/models 2>/dev/null|grep -q Qwen && { echo "### READY"; break; }; sleep 3; done
curl -s --max-time 3 http://localhost:8001/v1/models|grep -q Qwen || { echo "### SERVER FAIL"; kill -9 $SERVER_PID 2>/dev/null; exit 1; }

# suite (CE needs GPU -> CUDA_VISIBLE_DEVICES=0)
for ret in proprag dense hoprag hipporag2; do
  for bc in "musique musique musique" "hotpot hotpotqa hotpotqa" "2wiki 2wikimultihopqa 2wikimultihopqa"; do
    set -- $bc
    out=$R/perq/suite_${ret}_$1.json
    [ -f "${out%.json}_perq.jsonl" ] && { echo "### $ret/$1 perq already exists, skip"; continue; }
    echo "### $(date) suite-perq: $ret / $1"
    CUDA_VISIBLE_DEVICES=0 $V -u scripts/suite_qa.py "$ret" "$1" "$2" "$3" http://localhost:8001/v1 1000 "$out" 5 1
  done
done

# dense chaining ablation per-query (CPU spacy + LLM)
for bc in "musique musique" "hotpot hotpotqa" "2wiki 2wikimultihopqa"; do
  set -- $bc
  out=$R/perq/abl_dense_$1.json
  [ -f "${out%.json}_perq.jsonl" ] && { echo "### abl dense/$1 perq already exists, skip"; continue; }
  echo "### $(date) abl-perq dense: $1"
  CUDA_VISIBLE_DEVICES="" $V -u scripts/chaining_ablation_qa.py dense "$1" "$2" "$2" http://localhost:8001/v1 1000 "$out"
done

echo "### $(date) shutdown -- stop this script's vLLM server"
kill -9 $SERVER_PID 2>/dev/null; pkill -9 -P $SERVER_PID 2>/dev/null; fuser -k 8001/tcp 2>/dev/null
echo "### ALLDONE $(date)"
