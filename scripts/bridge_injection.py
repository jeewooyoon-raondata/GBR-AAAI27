"""Causal probe: does injecting the bridge entity into the query restore the
cross-encoder rank of the later-hop gold?

The Diagnosis section is observational: low query-gold overlap correlates with
deep pool rank, and the CE demotes gold. This script closes the causal chain by
a controlled intervention on MuSiQue (PropRAG pool, same setup as Table 1):

  A (orig)    CE scores the 50-candidate pool against the original question.
  B (bridge)  ... against the question + the annotated bridge entities (the
              intermediate-hop answers from `question_decomposition`).
  C (control) ... against the question + the bridge entities of the NEXT query
              in qid order — same token count/format, wrong entities. Controls
              for "any appended text" effects.

If the account is causal, the last-hop gold's CE rank should recover under B
but not under C, while the first-hop gold (already query-visible) should move
little under either.

usage: CUDA_VISIBLE_DEVICES=0 python scripts/bridge_injection.py [retr]
       (retr default proprag; writes results/BRIDGE_INJECTION.txt)
"""
import sys, json
import numpy as np
sys.path.insert(0, ".")
from src.common import data as D
from sentence_transformers import CrossEncoder

RET = sys.argv[1] if len(sys.argv) > 1 else "proprag"
PFX = "" if RET == "proprag" else f"{RET}_"
POOL = f"results/top50_{PFX}musique.jsonl"
OUT = "results/BRIDGE_INJECTION.txt"

corpus, by_text, by_title = D._load_corpus("musique")
recs = {r["id"]: r for r in json.load(open("data/musique.json"))}
top = {json.loads(l)["qid"]: json.loads(l) for l in open(POOL)}


def hop_gold(r):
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


def bridges(r):
    steps = r.get("question_decomposition", [])
    return [s.get("answer", "").strip() for s in steps[:-1] if s.get("answer", "").strip()]


# --- assemble the query set: >=2 hops, bridge annotated, last-hop gold in pool ---
qids = []
for qid, r in recs.items():
    if qid not in top:
        continue
    hg = hop_gold(r)
    if len(hg) < 2 or not bridges(r):
        continue
    pool = [c["pid"] for c in top[qid]["cands"]]
    if not any(p in pool for p in hg[-1]):
        continue  # last-hop gold not in pool: no reranker can recover it
    qids.append(qid)
print(f"[{RET}/musique] n={len(qids)} queries (>=2 hops, bridge annotated, last-hop gold in pool)", flush=True)

ctrl_of = {qid: bridges(recs[qids[(i + 1) % len(qids)]]) for i, qid in enumerate(qids)}

ce = CrossEncoder("BAAI/bge-reranker-large", max_length=512, device="cuda")


def queries(qid, cond):
    q = recs[qid]["question"]
    if cond == "orig":
        return q
    ent = bridges(recs[qid]) if cond == "bridge" else ctrl_of[qid]
    return f"{q} ({', '.join(ent)})"


# --- score all conditions in one flat batch per condition ---
ranks = {}   # cond -> {qid: {pid: CE rank (1-based)}}
for cond in ("orig", "bridge", "control"):
    pairs, spans = [], []
    for qid in qids:
        cands = top[qid]["cands"]
        qtext = queries(qid, cond)
        s = len(pairs)
        pairs += [(qtext, (c.get("title", "") + ": " + c.get("text", ""))[:2000]) for c in cands]
        spans.append((qid, s, len(pairs)))
    scores = ce.predict(pairs, batch_size=256, show_progress_bar=False)
    ranks[cond] = {}
    for qid, s, e in spans:
        cands = top[qid]["cands"]
        order = sorted(range(len(cands)), key=lambda i: -scores[s + i])
        ranks[cond][qid] = {cands[i]["pid"]: r + 1 for r, i in enumerate(order)}
    print(f"  scored {cond}: {len(pairs)} pairs", flush=True)


def collect(hop_ix):
    """Per condition: (list of CE ranks, top-5 hit flags) of the hop's gold, over
    queries where that hop's gold is in the pool."""
    out = {c: ([], []) for c in ranks}
    for qid in qids:
        hg = hop_gold(recs[qid])
        pids = [p for p in hg[hop_ix] if p in ranks["orig"][qid]]
        for p in pids:
            for c in ranks:
                r = ranks[c][qid][p]
                out[c][0].append(r); out[c][1].append(r <= 5)
    return out


lines = [f"Bridge-injection causal probe — {RET}/MuSiQue pool, bge-reranker-large, n={len(qids)}",
         "cond      last-hop gold: median CE rank / top-5 hit   first-hop gold: median CE rank / top-5 hit"]
last, first = collect(-1), collect(0)
for c in ("orig", "bridge", "control"):
    lr, lh = last[c]; fr, fh = first[c]
    lines.append(f"{c:<9} {np.median(lr):>5.1f} / {100*np.mean(lh):5.1f}%"
                 f"                        {np.median(fr):>5.1f} / {100*np.mean(fh):5.1f}%")

# paired per-passage rank deltas on the last-hop gold
dl_b = [ranks['bridge'][qid][p] - ranks['orig'][qid][p] for qid in qids
        for p in hop_gold(recs[qid])[-1] if p in ranks['orig'][qid]]
dl_c = [ranks['control'][qid][p] - ranks['orig'][qid][p] for qid in qids
        for p in hop_gold(recs[qid])[-1] if p in ranks['orig'][qid]]
lines.append(f"paired Δrank (last-hop gold, neg=better): bridge {np.mean(dl_b):+.2f} (median {np.median(dl_b):+.0f})"
             f" | control {np.mean(dl_c):+.2f} (median {np.median(dl_c):+.0f})")

txt = "\n".join(lines)
print(txt)
open(OUT, "w").write(txt + "\n")
print(f"-> {OUT}")
