#!/bin/bash
# PAPER: Table 8 (Appendix B backbone-scale) — 7B suite, 4 retrievers x {musique,hotpot,2wiki,mhrag}
# 7B backbone-sensitivity: rerun the main-results cells (Table 4; 12 Wikipedia + 4 MHRAG = 16 cells) with Qwen2.5-7B-Instruct-AWQ.
# e5 top-50 pool and corpus-NER fixed (model-independent). Only GB chain (Stage1)+RankGPT+SetR+reader swapped to 7B.
# Non-destructive to 14B assets: all outputs tagged _7b. Restartable (skip if exists).
# Safety: server pinned to GPU0 via CUDA_VISIBLE_DEVICES=0 (port 8001).
set -u
V=python; R=./results
export HF_HOME=./.hf_home; unset LD_LIBRARY_PATH
cd "$(dirname "$0")/.."; export PYTHONPATH=.
export LLM_MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"   # read by suite_qa.py + grounded_bridge_rerank.py
export GB_SUFFIX="_1000_7b"                          # 7B chain suffix read by suite_qa.py
LOG=$R/run_7b_suite.log
exec > >(tee -a "$LOG") 2>&1
echo "############ 7B SUITE START $(date) ############"

# --- Start server (GPU0:8001, 7B-AWQ; first run downloads from HF) ---
echo "### $(date) start server 7B (GPU0:8001)"
fuser -k 8001/tcp 2>/dev/null; sleep 2
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 $V -m vllm.entrypoints.openai.api_server \
  --model "$LLM_MODEL" --port 8001 --max-model-len 8192 \
  --quantization awq --gpu-memory-utilization 0.80 --enforce-eager > $R/serve_7b.log 2>&1 &
SERVER_PID=$!
for i in $(seq 1 200); do
  curl -s --max-time 2 http://localhost:8001/v1/models 2>/dev/null | grep -q 7B && { echo "### READY $(date)"; break; }
  kill -0 $SERVER_PID 2>/dev/null || { echo "### SERVER DIED, see serve_7b.log"; tail -20 $R/serve_7b.log; exit 1; }
  sleep 5
done
curl -s --max-time 3 http://localhost:8001/v1/models | grep -q 7B || { echo "### SERVER FAIL"; tail -20 $R/serve_7b.log; kill -9 $SERVER_PID 2>/dev/null; exit 1; }

cleanup(){ echo "### $(date) cleanup — stop this script's server"; kill -9 $SERVER_PID 2>/dev/null; pkill -9 -P $SERVER_PID 2>/dev/null; fuser -k 8001/tcp 2>/dev/null; }
trap cleanup EXIT

URL=http://localhost:8001/v1
run_cell(){
  local ret=$1 bench=$2 dataset=$3 cache=$4 N=$5
  local pfx=""; [ "$ret" != "proprag" ] && pfx="${ret}_"
  local top50=$R/top50_${pfx}${bench}.jsonl
  local gb=$R/gb_${pfx}${bench}_1000_7b.jsonl
  local out=$R/suite_${ret}_${bench}_7b.json
  if [ ! -s "$top50" ]; then echo "### [$ret/$bench] no top50 ($top50), skip"; return; fi
  # 1) regenerate GB chain (7B)
  if [ ! -s "$gb" ]; then
    echo "### $(date) [$ret/$bench] regenerate GB chain (7B) N=$N"
    CUDA_VISIBLE_DEVICES="" $V -u scripts/grounded_bridge_rerank.py "$top50" "$URL" "$N" "$gb" \
      > $R/gb_${ret}_${bench}_7b.log 2>&1 || { echo "### [$ret/$bench] GB failed"; tail -5 $R/gb_${ret}_${bench}_7b.log; return; }
  else echo "### [$ret/$bench] GB chain already exists, skip"; fi
  # 2) suite_qa (5 methods, 7B)
  if [ ! -s "$out" ]; then
    echo "### $(date) [$ret/$bench] suite_qa (7B)"
    CUDA_VISIBLE_DEVICES=0 $V -u scripts/suite_qa.py "$ret" "$bench" "$dataset" "$cache" "$URL" "$N" "$out" 5 1 \
      || { echo "### [$ret/$bench] suite failed"; return; }
  else echo "### [$ret/$bench] suite already exists, skip"; fi
}

# ===== Table 4 Wikipedia rows: 4 retriever × 3 multi-hop (N=1000) =====
for ret in proprag dense hoprag hipporag2; do
  run_cell $ret musique musique         musique         1000
  run_cell $ret hotpot  hotpotqa        hotpotqa        1000
  run_cell $ret 2wiki   2wikimultihopqa 2wikimultihopqa 1000
done

# ===== Table 4 MHRAG rows: 4 retriever × MultiHop-RAG (N=2255) =====
for ret in proprag dense hoprag hipporag2; do
  run_cell $ret multihoprag multihoprag multihoprag 2255
done

echo "############ 7B SUITE ALLDONE $(date) ############"
