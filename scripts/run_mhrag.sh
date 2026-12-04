#!/bin/bash
# PAPER: Tables 3/13 (MultiHop-RAG) — dense suite
# MultiHopRAG (dense) full pipeline: top50 cache -> corpus-NER -> GB dump -> suite_qa (5 methods).
# N=2255 (all non-null). Cleanup targets only this script's vLLM server (port 8001).
set -u
V=python; R=./results; N=2255
export HF_HOME=./.hf_home; unset LD_LIBRARY_PATH
cd "$(dirname "$0")/.."; export PYTHONPATH=.
mkdir -p ./cache/dense $R/perq

TOP=$R/top50_dense_multihoprag.jsonl
GB=$R/gb_dense_multihoprag_1000.jsonl          # suite_qa fixes the _1000 suffix
NER=$R/corpus_ner_multihoprag.pkl

# 1) dense top50 (e5, GPU0, no server needed)
if [ ! -f "$TOP" ]; then
  echo "### $(date) top50 cache (dense e5)"
  CUDA_VISIBLE_DEVICES=0 $V -u scripts/cache_top50_any.py configs/dense_multihoprag.json $N "$TOP"
fi
# 2) corpus-NER (CPU)
if [ ! -f "$NER" ]; then
  echo "### $(date) corpus-NER"
  CUDA_VISIBLE_DEVICES="" $V -u scripts/build_corpus_ner.py multihoprag
fi
# 3) start server
echo "### $(date) start server (GPU0:8001, awq)"
fuser -k 8001/tcp 2>/dev/null; sleep 2
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 $V -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-14B-Instruct-AWQ --port 8001 --max-model-len 8192 \
  --quantization awq --gpu-memory-utilization 0.80 --enforce-eager > $R/serve_mhrag.log 2>&1 &
SERVER_PID=$!
for i in $(seq 1 80); do curl -s --max-time 2 http://localhost:8001/v1/models 2>/dev/null|grep -q Qwen && { echo "### READY"; break; }; sleep 3; done
curl -s --max-time 3 http://localhost:8001/v1/models|grep -q Qwen || { echo "### SERVER FAIL"; kill -9 $SERVER_PID 2>/dev/null; exit 1; }
# 4) GB dump
if [ ! -f "$GB" ]; then
  echo "### $(date) GB dump"
  CUDA_VISIBLE_DEVICES="" $V -u scripts/grounded_bridge_rerank.py "$TOP" http://localhost:8001/v1 $N "$GB"
fi
# 5) suite_qa (multihop -> resolve ON: degcap=5 addcap=1)
echo "### $(date) suite_qa dense/multihoprag"
CUDA_VISIBLE_DEVICES=0 $V -u scripts/suite_qa.py dense multihoprag multihoprag multihoprag http://localhost:8001/v1 $N $R/perq/suite_dense_multihoprag.json 5 1

echo "### $(date) shutdown -- stop this script's vLLM server"
kill -9 $SERVER_PID 2>/dev/null; pkill -9 -P $SERVER_PID 2>/dev/null; fuser -k 8001/tcp 2>/dev/null
echo "### ALLDONE $(date)"
