"""Verify the grounding-step statistics quoted in the paper, LLM-free, from frozen artifacts.

Reproduces three claims (run from the repo root; CPU-only):

 (1) Sign test / bootstrap for chain->resolve (Analysis, "What grounding recovers"):
     adds gold on 32 queries vs removes on 11 over 3,000 (two-sided sign test p~.002);
     pooled per-query recall@5 delta +0.30 pts (paired bootstrap p~.0002; MuSiQue alone
     +0.51, p~.016).
     Inputs: results/perq/abl_dense_{musique,hotpot,2wiki}_perq.jsonl

 (2) Single-hop open-gate counterfactual (Method, "Selection"):
     leaving the gate open (theta=5) on single-hop changes recall@5 by only
     +0.4 (NQ) / +0.3 (PopQA) -- the theta=0 switch is not load-bearing.
     Inputs: results/pools/{top50_nq,top50_popqa}_slim.jsonl,
             results/pools/gb_{nq,popqa}_1000.jsonl,
             results/corpus_ner_{nq_rear,popqa}.pkl

 (3) MultiHop-RAG margin attribution (Analysis, "Coverage and recovery"):
     replaying GBR without Stage 2 moves MultiHop-RAG recall@5 by <= +0.14
     (fires ~5%), so the SetR margin there is attributable to chaining.
     Inputs: results/pools/{top50_multihoprag,top50_dense_multihoprag}_slim.jsonl,
             results/pools/gb_{,dense_}multihoprag_1000.jsonl,
             results/corpus_ner_multihoprag.pkl
     Sanity: the full replay must reproduce the suite gbr pids exactly
             (results/perq/suite_{proprag,dense}_multihoprag_perq.jsonl).

usage: python scripts/verify_grounding_stats.py
"""
# PAPER: Analysis "What grounding recovers" (sign test), Method "Selection" (open gate),
#        Analysis "Coverage and recovery" (MHRAG attribution)
import json, pickle, re
from collections import Counter
from math import comb

import numpy as np
import spacy

nlp = spacy.load("en_core_web_sm", disable=["lemmatizer", "parser"])
ENT = {"PERSON","ORG","GPE","LOC","WORK_OF_ART","FAC","EVENT","NORP","PRODUCT","LAW"}
_DATE = re.compile(r"^(january|february|march|april|may|june|july|august|september|october|november|december|\d[\d\s,]*)$")
DEGCAP, ADDCAP = 5, 1

def norm(s): return re.sub(r"\s+"," ",str(s).lower()).strip()
def ch_text(ch): return (" ".join(str(x) for x in ch) if isinstance(ch,list) else str(ch)) if ch else ""
def cited(ch, candp):
    o=[]
    for m in re.findall(r"\[(\d+)\]", ch_text(ch)):
        k=int(m)
        if 1<=k<=len(candp): o.append(candp[k-1])
    return list(dict.fromkeys(o))
def chain_ents(ch):
    txt=ch_text(ch); o=[]; seen=set()
    for e in nlp(txt).ents:
        t=norm(e.text)
        if e.label_ in ENT and len(t)>=4 and not _DATE.match(t) and t not in seen: seen.add(t); o.append(t)
    return o
def fill5(pids, candp):
    out=list(dict.fromkeys(pids)); seen=set(out)
    for p in candp:
        if len(out)>=5: break
        if p not in seen: out.append(p); seen.add(p)
    return out[:5]
def loadj(p): return {json.loads(l)["qid"]: json.loads(l) for l in open(p) if l.strip()}
def load_df(cache):
    pid2ents = pickle.load(open(f"results/corpus_ner_{cache}.pkl","rb"))
    df = Counter()
    for ents in pid2ents.values():
        for e in set(ents): df[e]+=1
    return pid2ents, df

def gbr_replay(candp, gb, chain, pid2ents, df, degcap=DEGCAP, addcap=ADDCAP):
    """Mirror of suite_qa.gbr: cited-or-fallback base + gated entity insert + fill5."""
    c = cited(chain, candp); base = c if c else list(gb)
    spec = [e for e in chain_ents(chain) if 1 <= df.get(e,0) <= degcap] if degcap > 0 else []
    gsug = []
    for p in candp:
        if p in base or p in gsug: continue
        if any(e in set(pid2ents.get(p,[])) for e in spec): gsug.append(p)
        if len(gsug) >= addcap: break
    return fill5(base, candp), fill5(base+gsug, candp)   # (chain-only, full)

def binom_two_sided(k, n):
    if n == 0: return float("nan")
    pk = comb(n,k)/2**n
    return min(1.0, sum(comb(n,i)/2**n for i in range(n+1) if comb(n,i)/2**n <= pk+1e-15))

rng = np.random.default_rng(0)

# ---------------------------------------------------------------- (1) sign test
print("== (1) chain->resolve sign test / bootstrap (Dense, abl perq) ==")
tot_add=tot_drop=0; all_d=[]
for stem in ["musique","hotpot","2wiki"]:
    add=drop=0; deltas=[]
    for r in loadj(f"results/perq/abl_dense_{stem}_perq.jsonl").values():
        gold=set(r["gold"])
        if not gold: continue
        ch=set(r["methods"]["chain"]["pids"][:5]); rs=set(r["methods"]["resolve"]["pids"][:5])
        rec=len(gold&(rs-ch)); lost=len(gold&(ch-rs))
        deltas.append((len(gold&rs)-len(gold&ch))/len(gold))
        if rec>lost: add+=1
        elif lost>rec: drop+=1
    d=np.array(deltas)
    boots=rng.choice(d,size=(10000,len(d)),replace=True).mean(axis=1)
    p=2*min((boots<=0).mean(),(boots>=0).mean())
    print(f"  {stem:8} +goldq={add:3d} -goldq={drop:2d} signp={binom_two_sided(add,add+drop):.4f} dR@5={100*d.mean():+.2f} bootp={p:.4f}")
    tot_add+=add; tot_drop+=drop; all_d.append(d)
d=np.concatenate(all_d)
boots=rng.choice(d,size=(10000,len(d)),replace=True).mean(axis=1)
p=2*min((boots<=0).mean(),(boots>=0).mean())
print(f"  Overall  +goldq={tot_add} -goldq={tot_drop} signp={binom_two_sided(tot_add,tot_add+tot_drop):.4f} "
      f"dR@5={100*d.mean():+.2f} bootp={p:.4f}   [paper: 32 vs 11, p=.002; +0.30, p=.0002]")

# ---------------------------------------------------------------- (2) open gate
print("== (2) single-hop open-gate counterfactual (theta=5 vs GB-core) ==")
for bench,cache in [("nq","nq_rear"),("popqa","popqa")]:
    top=loadj(f"results/pools/top50_{bench}_slim.jsonl")
    gbd=loadj(f"results/pools/gb_{bench}_1000.jsonl")
    pid2ents,df=load_df(cache)
    rc=[];ro=[]
    for qid,r in top.items():
        gold=set(r["gold"])
        if not gold or qid not in gbd: continue
        candp=[c["pid"] for c in r["cands"]]
        core,openg=gbr_replay(candp, gbd[qid]["gb_top5"][:5], gbd[qid].get("chain"), pid2ents, df)
        rc.append(len(gold&set(core))/len(gold)); ro.append(len(gold&set(openg))/len(gold))
    print(f"  {bench:6} GB-core R@5={100*np.mean(rc):.1f} open(th=5) R@5={100*np.mean(ro):.1f} "
          f"delta={100*(np.mean(ro)-np.mean(rc)):+.2f}   [paper: +0.4 NQ / +0.3 PopQA]")

# ---------------------------------------------------------------- (3) MHRAG attribution
print("== (3) MultiHop-RAG margin attribution (chain-only vs full GBR) ==")
pid2ents,df=load_df("multihoprag")
for ret,pfx in [("dense","dense_"),("proprag","")]:
    top=loadj(f"results/pools/top50_{pfx}multihoprag_slim.jsonl")
    gbd=loadj(f"results/pools/gb_{pfx}multihoprag_1000.jsonl")
    pq=loadj(f"results/perq/suite_{ret}_multihoprag_perq.jsonl")
    rc=[];rf=[];fires=0;n=0;sane=0
    for qid,r in pq.items():
        gold=set(r["gold"])
        if not gold or qid not in gbd or qid not in top: continue
        candp=[c["pid"] for c in top[qid]["cands"]]
        core,full=gbr_replay(candp, gbd[qid]["gb_top5"][:5], gbd[qid].get("chain"), pid2ents, df)
        n+=1
        if full==r["methods"]["gbr"]["pids"][:5]: sane+=1
        if core!=full: fires+=1
        rc.append(len(gold&set(core))/len(gold)); rf.append(len(gold&set(full))/len(gold))
    print(f"  {ret:8} n={n} replay==suite {100*sane/n:.0f}% chain-only={100*np.mean(rc):.1f} "
          f"full={100*np.mean(rf):.1f} resolve d={100*(np.mean(rf)-np.mean(rc)):+.2f} fires={100*fires/n:.1f}%"
          f"   [paper: <= +0.14, fires ~5%]")
