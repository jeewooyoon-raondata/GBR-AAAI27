"""C1 diagnosis quantification (proprag, 3 multi-hop benchmarks).
 (i)   funnel: recall@5/10/20/50, fraction of top-5 misses at ranks 6-50 => selection bottleneck
 (ii)  invisibility: gold-query lexical overlap (Jaccard) vs pool rank (low-overlap gold sits deeper)
 (iii) cross-encoder demotion: #gold in top-5, base vs bge (negative on multi-hop?)
 (iv)  invisibility of GBR-recovered gold: overlap of gold GBR recovers over base vs all gold
"""
# PAPER: Table 1 (Diagnosis i/ii/iii: selection gap, overlap-rank corr, cross-encoder demotion)
import sys, json, re
import numpy as np
sys.path.insert(0,".")
from src.common.data import load_dataset

# Runs from the bundled overlap cache (results/cache/overlap_*.jsonl) when the
# Stage-0 corpora are absent; with corpora fetched it recomputes from text (identical).
import os as _os

# (label, file-stem, dataset-name)
BENCH=[("musique","musique","musique"),("hotpot","hotpot","hotpotqa"),
       ("2wiki","2wiki","2wikimultihopqa"),("mhrag","multihoprag","multihoprag")]
STOP=set("the a an of to in on at and or for with by from as is are was were be been being this that these those it its his her their they them he she who whom which what when where how why does do did has have had will would can could may might not no".split())
def toks(s):
    return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if len(w)>=3 and w not in STOP}
def jac(a,b):
    A,B=toks(a),toks(b)
    return len(A&B)/len(A|B) if (A or B) else 0.0
def gtext_fn(dsn):
    if dsn=="multihoprag":
        cj=json.load(open("data/multihoprag_corpus.json"))
        return lambda g:(cj[g]["title"]+". "+cj[g]["text"]) if 0<=g<len(cj) else ""
    corpus=load_dataset(dsn).corpus
    return lambda g:(corpus[g].title+". "+corpus[g].text) if 0<=g<len(corpus) else ""
def jac_provider(stem,dsn):
    """j(qid,q,g): gold-query Jaccard — from corpus text if fetched, else bundled cache."""
    src="data/multihoprag_corpus.json" if dsn=="multihoprag" else f"data/{dsn}_corpus.json"
    if _os.path.exists(src):
        gtext=gtext_fn(dsn)
        return lambda qid,q,g: jac(q,gtext(g))
    cachep=f"results/cache/overlap_{stem}.jsonl"
    if not _os.path.exists(cachep):
        sys.exit(f"[quant_c1] need either {src} (data/DATASETS.md) or bundled {cachep}")
    JC={}
    for l in open(cachep):
        d=json.loads(l); JC[d["qid"]]={int(k):v for k,v in d["jac"].items()}
    return lambda qid,q,g: JC[qid][g]
def qkey(d): return d.get("qid") or d.get("id")

print("="*70)
for b,stem,dsn in BENCH:
    top={qkey(json.loads(l)):json.loads(l) for l in open(f"results/pools/top50_{stem}_slim.jsonl")}
    jj=jac_provider(stem,dsn)
    pq={json.loads(l)["qid"]:json.loads(l) for l in open(f"results/perq/suite_proprag_{stem}_perq.jsonl")}
    qids=[q for q in top if q in pq]
    # (i) funnel + gold rank
    R={k:[] for k in (5,10,20,50)}; miss5_pos=[]; gold_ranks=[]
    jr=[]  # (jaccard, rank) for gold present in pool
    for qid in qids:
        t=top[qid]; gold=set(t["gold"]);
        if not gold: continue
        cand=[c["pid"] for c in t["cands"]]; pos={p:i+1 for i,p in enumerate(cand)}
        q=t["question"]
        for k in (5,10,20,50): R[k].append(len(gold & set(cand[:k]))/len(gold))
        for g in gold:
            if g in pos:
                gold_ranks.append(pos[g])
                if pos[g]>5: miss5_pos.append(pos[g])
                jr.append((jj(qid,q,g), pos[g]))
    n=len(qids)
    print(f"[{b}] n={n}")
    print(f"  (i) funnel recall@: 5={np.mean(R[5])*100:.1f} 10={np.mean(R[10])*100:.1f} 20={np.mean(R[20])*100:.1f} 50={np.mean(R[50])*100:.1f}  (@50-@5={np.mean(R[50])*100-np.mean(R[5])*100:+.1f})")
    in6_50=sum(1 for p in gold_ranks if 6<=p<=50); tot=len(gold_ranks)
    print(f"     gold position: median rank {int(np.median(gold_ranks))} | outside top-5 but rank 6-50 (recoverable): {in6_50}/{tot}={in6_50/tot*100:.0f}%")
    # (ii) invisibility: median rank per Jaccard tercile
    arr=np.array(jr); js=arr[:,0]; rk=arr[:,1]
    q1,q2=np.percentile(js,[33,66])
    lo=rk[js<=q1]; mid=rk[(js>q1)&(js<=q2)]; hi=rk[js>q2]
    pear=np.corrcoef(js,rk)[0,1]
    print(f"  (ii) invisibility (gold-query Jaccard vs rank): low-overlap median rank {int(np.median(lo))} / mid {int(np.median(mid))} / high-overlap median rank {int(np.median(hi))} | corr(overlap,rank)={pear:+.3f}")
    print(f"     (lower-overlap gold sits at deeper ranks => query-invisible)")
    # (iii) cross-encoder demotion
    def g5(m): return np.mean([len(set(pq[q]['gold']) & set(pq[q]['methods'][m]['pids'][:5])) for q in qids if pq[q]['gold']])
    gb_,gbge=g5("base"),g5("bge")
    print(f"  (iii) #gold in top-5: base {gb_:.2f} -> bge {gbge:.2f}  (Δ={gbge-gb_:+.2f}, negative = cross-encoder demotes gold)")
    # (iv) invisibility of gold recovered by GBR
    rec_j=[]; all_j=[]
    for qid in qids:
        gold=set(pq[qid]['gold']);
        if not gold: continue
        q=top[qid]['question']
        base5=set(pq[qid]['methods']['base']['pids'][:5]); gbr5=set(pq[qid]['methods']['gbr']['pids'][:5])
        for g in gold:
            j=jj(qid,q,g)
            all_j.append(j)
            if g in gbr5 and g not in base5: rec_j.append(j)
    print(f"  (iv) median overlap of gold GBR recovers over base ={np.median(rec_j):.3f} vs all gold ={np.median(all_j):.3f}  (recovered gold more invisible? {'yes' if np.median(rec_j)<np.median(all_j) else 'no'}, {len(rec_j)} recovered)")
    print()
