"""Causal probe replication on 2WikiMultiHopQA (mirrors scripts/bridge_injection.py).

2Wiki annotates evidence triple chains; for bridge-style questions (compositional,
inference) the intermediate entities are the objects of all but the last triple.
The last-hop gold passage is the one titled by the LAST triple's subject (= the
bridge); the first-hop gold is titled by the first triple's subject (query-named).

usage: CUDA_VISIBLE_DEVICES=0 python scripts/bridge_injection_2wiki.py [retr]
       (default proprag; writes results/BRIDGE_INJECTION_2WIKI.txt)
"""
import sys, json, re
import numpy as np
sys.path.insert(0, ".")
from src.common import data as D
from sentence_transformers import CrossEncoder

RET = sys.argv[1] if len(sys.argv) > 1 else "proprag"
PFX = "" if RET == "proprag" else f"{RET}_"
POOL = f"results/top50_{PFX}2wiki.jsonl"
OUT = "results/BRIDGE_INJECTION_2WIKI.txt"

norm = lambda s: re.sub(r"\s+", " ", str(s).lower()).strip()
ds = D.load_dataset("2wikimultihopqa", limit=None)
corpus = ds.corpus
by_title = {}
for i, p in enumerate(corpus):
    by_title.setdefault(norm(p.title), []).append(i)
recs = {r["_id"]: r for r in json.load(open("data/2wikimultihopqa.json"))}
top = {json.loads(l)["qid"]: json.loads(l) for l in open(POOL)}


def bridges(r):
    ev = r.get("evidences", [])
    return [e[2].strip() for e in ev[:-1] if len(e) == 3 and e[2].strip()]


def hop_pids(r, which):
    """pids of the first-hop (subject of first triple) / last-hop (subject of last
    triple) gold passage, via title match restricted to annotated gold titles."""
    ev = r.get("evidences", [])
    if not ev:
        return set()
    t = norm(ev[0][0]) if which == "first" else norm(ev[-1][0])
    gold_titles = {norm(sf[0]) for sf in r.get("supporting_facts", [])}
    if t not in gold_titles:
        return set()
    return set(by_title.get(t, []))


qids = []
for qid, r in recs.items():
    if qid not in top or r.get("type") not in ("compositional", "inference"):
        continue
    br = bridges(r)
    lh = hop_pids(r, "last")
    fh = hop_pids(r, "first")
    if not br or not lh or not fh or lh == fh:
        continue
    pool = [c["pid"] for c in top[qid]["cands"]]
    if not any(p in pool for p in lh):
        continue
    qids.append(qid)
print(f"[{RET}/2wiki] n={len(qids)} (compositional/inference, bridge annotated, last-hop gold in pool)", flush=True)

ctrl_of = {qid: bridges(recs[qids[(i + 1) % len(qids)]]) for i, qid in enumerate(qids)}
ce = CrossEncoder("BAAI/bge-reranker-large", max_length=512, device="cuda")


def queries(qid, cond):
    q = recs[qid]["question"]
    if cond == "orig":
        return q
    ent = bridges(recs[qid]) if cond == "bridge" else ctrl_of[qid]
    return f"{q} ({', '.join(ent)})"


ranks = {}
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


def collect(which):
    out = {c: ([], []) for c in ranks}
    for qid in qids:
        pids = [p for p in hop_pids(recs[qid], which) if p in ranks["orig"][qid]]
        for p in pids:
            for c in ranks:
                r = ranks[c][qid][p]
                out[c][0].append(r); out[c][1].append(r <= 5)
    return out


lines = [f"Bridge-injection causal probe (replication) — {RET}/2Wiki pool, bge-reranker-large, n={len(qids)}",
         "cond      last-hop gold: median CE rank / top-5 hit   first-hop gold: median CE rank / top-5 hit"]
last, first = collect("last"), collect("first")
for c in ("orig", "bridge", "control"):
    lr, lh = last[c]; fr, fh = first[c]
    lines.append(f"{c:8}  {np.median(lr):5.1f} / {100*np.mean(lh):5.1f}%"
                 f"                          {np.median(fr):5.1f} / {100*np.mean(fh):5.1f}%")
dl = np.mean(np.array(last["bridge"][0]) - np.array(last["orig"][0]))
dc = np.mean(np.array(last["control"][0]) - np.array(last["orig"][0]))
lines.append(f"paired Δrank (last-hop gold, neg=better): bridge {dl:+.2f} | control {dc:+.2f}")
txt = "\n".join(lines)
print(txt)
open(OUT, "w").write(txt + "\n")
