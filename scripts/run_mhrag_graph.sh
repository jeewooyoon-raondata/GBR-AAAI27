#!/bin/bash
# PAPER: Tables 3/13 (MultiHop-RAG) — proprag/hoprag/hipporag2 suite
# MultiHopRAG graph retrievers (proprag/hoprag/hipporag2): index→top50→GB dump→suite_qa (5 methods).
# N=2255. Reuse corpus_ner_multihoprag.pkl. Server stays resident. Cleanup targets only this script's vLLM server (port 8001).
# Resumable: skip each stage if output exists, extraction resumes from extractions.jsonl.
set -u
V=python; R=./results; N=2255
export HF_HOME=./.hf_home; unset LD_LIBRARY_PATH
cd "$(dirname "$0")/.."; export PYTHONPATH=.; mkdir -p $R/perq

echo "### $(date) start server (GPU0:8001, awq)"
fuser -k 8001/tcp 2>/dev/null; sleep 2
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 $V -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-14B-Instruct-AWQ --port 8001 --max-model-len 8192 \
  --quantization awq --gpu-memory-utilization 0.80 --enforce-eager > $R/serve_mhgraph.log 2>&1 &
SERVER_PID=$!
for i in $(seq 1 80); do curl -s --max-time 2 http://localhost:8001/v1/models 2>/dev/null|grep -q Qwen && { echo "### READY"; break; }; sleep 3; done
curl -s --max-time 3 http://localhost:8001/v1/models|grep -q Qwen || { echo "### SERVER FAIL"; kill -9 $SERVER_PID 2>/dev/null; exit 1; }

for r in proprag hoprag hipporag2; do
  cfg=configs/${r}_multihoprag.json
  TOP=$R/top50_${r}_multihoprag.jsonl; GB=$R/gb_${r}_multihoprag_1000.jsonl
  OUT=$R/perq/suite_${r}_multihoprag.json
  echo "######## $(date) RETRIEVER=$r ########"
  # 1) index (LLM extraction, GPU0 e5 shared)
  echo "### $(date) [$r] index build"
  CUDA_VISIBLE_DEVICES=0 $V -u scripts/run_index.py --config $cfg
  # 2) top50 (load cache, e5)
  if [ ! -f "$TOP" ]; then echo "### $(date) [$r] top50"; CUDA_VISIBLE_DEVICES=0 $V -u scripts/cache_top50_any.py $cfg $N "$TOP"; fi
  # 3) GB dump
  if [ ! -f "$GB" ]; then echo "### $(date) [$r] GB dump"; CUDA_VISIBLE_DEVICES="" $V -u scripts/grounded_bridge_rerank.py "$TOP" http://localhost:8001/v1 $N "$GB"; fi
  # 4) suite_qa (multi-hop resolve ON)
  if [ ! -f "${OUT%.json}_perq.jsonl" ]; then echo "### $(date) [$r] suite_qa"; CUDA_VISIBLE_DEVICES=0 $V -u scripts/suite_qa.py $r multihoprag multihoprag multihoprag http://localhost:8001/v1 $N "$OUT" 5 1; fi
done

echo "### $(date) shutdown — stop this script's vLLM server"
kill -9 $SERVER_PID 2>/dev/null; pkill -9 -P $SERVER_PID 2>/dev/null; fuser -k 8001/tcp 2>/dev/null
echo "### ALLDONE $(date)"
