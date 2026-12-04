"""Diagnosis: hop-resolved view of the query-invisible bridge (MuSiQue).

MuSiQue annotates an ordered `question_decomposition`; step k's question refers to
step k-1's answer (the bridge), so the LAST step's support passage is reachable
only through the bridge entity, not the query surface. We map each decomposition
step's support paragraph to its corpus pid (same `_match_gold` the loader uses) and
measure, over the retriever's frozen top-50 pool, how often the first- vs last-hop
gold passage lands in the top-5 and at what median pool rank.

Reproduces the Diagnosis paragraph "The miss is the later hop":
  FIRST-hop gold: top-5 hit 83.5%, median pool-rank 1
  LAST-hop  gold: top-5 hit 60.9%, median pool-rank 4   (-22.6 pt gap)

usage: python scripts/diag_hops.py            # PropRAG pool (paper)
       python scripts/diag_hops.py dense      # other retriever pool
"""
# PAPER: Diagnosis 'The miss is the later hop' (first 83.5% / last 60.9%, -22.6pt; MuSiQue)
import sys, json
import numpy as np
sys.path.insert(0, ".")
from src.common import data as D
import os
# Runs from the bundled hop-split cache (results/cache/hopsplit_musique.jsonl) when the
# Stage-0 corpus is absent; with data/musique.json + corpus fetched it recomputes (identical).

RET = sys.argv[1] if len(sys.argv) > 1 else "proprag"
PFX = "" if RET == "proprag" else f"{RET}_"
POOL = f"results/pools/top50_{PFX}musique_slim.jsonl"

top = {json.loads(l)["qid"]: json.loads(l) for l in open(POOL)}
if os.path.exists("data/musique_corpus.json") and os.path.exists("data/musique.json"):
    corpus, by_text, by_title = D._load_corpus("musique")
    _raw = {r["id"]: r for r in json.load(open("data/musique.json"))}
    def _hop_gold(r):
        paras = r.get("paragraphs", [])
        out = []
        for step in r.get("question_decomposition", []):
            idx = step.get("paragraph_support_idx")
            if idx is None or idx >= len(paras):
                out.append(set()); continue
            p = paras[idx]
            out.append(set(D._match_gold(p.get("title", ""), p.get("paragraph_text", ""),
                                         by_text, by_title)))
        return out
    recs = {qid: _hop_gold(r) for qid, r in _raw.items()}
else:
    CACHE = "results/cache/hopsplit_musique.jsonl"
    if not os.path.exists(CACHE):
        sys.exit("[diag_hops] need either data/musique{_corpus,}.json (data/DATASETS.md) "
                 f"or the bundled {CACHE}")
    recs = {}
    for l in open(CACHE):
        d = json.loads(l); recs[d["qid"]] = [set(h) for h in d["hops"]]

firstR = []; lastR = []; first_hit = []; last_hit = []; nq = 0; nhops = []
for qid, hg in recs.items():
    if qid not in top:
        continue
    pool = [c["pid"] for c in top[qid]["cands"]]; top5 = set(pool[:5])
    if len(hg) < 2:
        continue
    nq += 1; nhops.append(len(hg))
    for pid in hg[0]:
        if pid in pool:
            firstR.append(pool.index(pid) + 1); first_hit.append(pid in top5)
    for pid in hg[-1]:
        if pid in pool:
            lastR.append(pool.index(pid) + 1); last_hit.append(pid in top5)

print(f"MuSiQue / {RET} pool   n={nq} (>=2-hop)   mean #hops={np.mean(nhops):.2f}")
print(f"  FIRST-hop gold (query-visible entry): top-5 hit={np.mean(first_hit)*100:.1f}%"
      f"  median pool-rank={np.median(firstR):.0f}  (n={len(firstR)})")
print(f"  LAST-hop  gold (bridge-dependent)   : top-5 hit={np.mean(last_hit)*100:.1f}%"
      f"  median pool-rank={np.median(lastR):.0f}  (n={len(lastR)})")
print(f"  => last-hop top-5 hit is {np.mean(last_hit)*100-np.mean(first_hit)*100:+.1f} pt vs first-hop")
