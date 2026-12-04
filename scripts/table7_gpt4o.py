"""Table 7 — frontier-LLM (GPT-4o) generalization, recomputed from frozen records.

GB-core (chaining stage only; grounding omitted) vs the no-rerank base, with GPT-4o as
the reranking LLM on the Dense retriever, n=300 per benchmark (selection only, no
reader). The frozen per-query records in results/gpt4o/ store the base and GB-core
top-5 pids, so this is a deterministic no-GPU recompute; regenerating the records
themselves needs the GPT-4o API.

Expected (paper Table 7): MuSiQue 54.2->65.4 (+11.2), HotpotQA 86.8->95.3 (+8.5),
2Wiki 70.8->80.7 (+9.9); help/hurt 204/7 over the three benchmarks.

usage: python scripts/table7_gpt4o.py
"""
# PAPER: Table 7 (frontier-LLM generalization; Appendix B)
import json

import numpy as np

tot_help = tot_hurt = 0
print("#### Table 7 — GPT-4o GB-core vs base (Dense, recall@5, n=300)")
for bench in ["musique", "hotpot", "2wiki"]:
    rows = [json.loads(l) for l in open(f"results/gpt4o/gpt4o_dense_{bench}_300.jsonl") if l.strip()]
    rb, rg, h, u = [], [], 0, 0
    for r in rows:
        gold = set(r["gold"])
        if not gold:
            continue
        b5 = len(gold & set(r["base_top5"][:5])) / len(gold)
        g5 = len(gold & set(r["gb_top5"][:5])) / len(gold)
        rb.append(b5); rg.append(g5)
        if g5 > b5: h += 1
        elif g5 < b5: u += 1
    print(f"  {bench:8} n={len(rb)}  base={100*np.mean(rb):.1f}  GB-core={100*np.mean(rg):.1f}  "
          f"delta={100*(np.mean(rg)-np.mean(rb)):+.1f}  help={h} hurt={u}")
    tot_help += h; tot_hurt += u
print(f"  help/hurt over the three benchmarks: {tot_help}/{tot_hurt}   [paper: 204/7]")
