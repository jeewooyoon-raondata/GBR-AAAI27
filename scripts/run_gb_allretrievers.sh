#!/bin/bash
# PAPER: Method Stage 1 — GB chains for dense/hipporag/hipporag2/hoprag (feeds suite_qa)
# 4 retrievers × 3 benches: top-50 cache → GB (vLLM). Save chain dump. Accumulate result summary.
cd "$(dirname "$0")/.."; export PYTHONPATH=.
VENV=python
R=./results
SUM=$R/gb_allretrievers_summary.txt
echo "START $(date)" > $SUM
for r in dense hipporag hipporag2 hoprag; do
  for b in musique hotpot 2wiki; do
    cfg=configs/${r}_${b}.json
    top50=$R/top50_${r}_${b}.jsonl
    gbout=$R/gb_${r}_${b}_1000.jsonl
    [ -f "$cfg" ] || { echo "[$r/$b] no config, skip" | tee -a $SUM; continue; }
    echo "[$r/$b] cache $(date +%T)" | tee -a $SUM
    if [ ! -s "$top50" ]; then
      CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD $VENV scripts/cache_top50_any.py $cfg 1000 $top50 > $R/cache_${r}_${b}.log 2>&1
    fi
    [ -s "$top50" ] || { echo "[$r/$b] cache failed, skip" | tee -a $SUM; continue; }
    echo "[$r/$b] GB $(date +%T)" | tee -a $SUM
    PYTHONPATH=$PWD $VENV scripts/grounded_bridge_rerank.py $top50 \
      http://localhost:8001/v1 http://localhost:8001/v1 1000 $gbout > $R/gb_${r}_${b}.log 2>&1
    echo "[$r/$b] ==>" | tee -a $SUM
    grep -A2 "===" $R/gb_${r}_${b}.log | tee -a $SUM
  done
done
echo "ALL_DONE $(date)" | tee -a $SUM
