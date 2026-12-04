#!/bin/bash
# PAPER: Method Stage 1 — GB chains for proprag x {musique,hotpot,2wiki} (feeds suite_qa)
# GB full 1000 × 3 benchmarks (musique/hotpot/2wiki), per-query dump + aggregate log
cd "$(dirname "$0")/.."; export PYTHONPATH=.
VENV=python
R=./results
for b in musique hotpot 2wiki; do
  echo "[$b] start $(date +%T)"
  PYTHONPATH=$PWD $VENV scripts/grounded_bridge_rerank.py \
    results/top50_${b}.jsonl http://localhost:8001/v1 http://localhost:8001/v1 \
    1000 $R/gb_${b}_1000.jsonl > $R/gb_${b}_1000.log 2>&1
  echo "[$b done] $(date +%T)  ->"; grep -A2 "===" $R/gb_${b}_1000.log
done
echo "GB_FULL1000_ALL_DONE $(date +%T)"
