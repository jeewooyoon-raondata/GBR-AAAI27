"""Build results/cache/ — small derived artifacts that let the diagnosis targets
(Table 1, Table 3, Table 12, diag, Fig 2) run WITHOUT the fetched Wikipedia corpora.

The cached quantities are exactly what those scripts read from the corpus text:
  overlap_{stem}.jsonl   per query: gold-pid -> gold-query Jaccard (same toks/jac
                         as quant_c1/make_figures_c1; ranks come from bundled pools)
  hopsplit_musique.jsonl per query: decomposition-ordered gold pid sets
                         (same _match_gold mapping diag_hops uses)
  dataset_stats.json     per benchmark: #Q / #Psg / Gold-per-query (Table 3)

Run in a checkout that HAS the Stage-0 corpora (data/{name}_corpus.json [+ data/musique.json]);
the outputs are bundled so a reviewer needs neither corpora nor GPU for these targets.
usage: python scripts/build_repro_cache.py
"""
import sys, json, os, re
sys.path.insert(0, ".")
import numpy as np
from src.common.data import load_dataset
from src.common import data as D

# --- identical to quant_c1.py / make_figures_c1.py (keep in sync) ---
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
def qkey(d): return d.get("qid") or d.get("id")

def pool_path(stem):
    for p in (f"results/pools/top50_{stem}_slim.jsonl", f"results/top50_{stem}.jsonl"):
        if os.path.exists(p): return p
    sys.exit(f"[cache] no pool file for {stem}")

os.makedirs("results/cache", exist_ok=True)

# 1) gold-query overlap cache (PropRAG pools; consumed by quant_c1 + fig_c1)
BENCH=[("musique","musique"),("hotpot","hotpotqa"),("2wiki","2wikimultihopqa"),
       ("multihoprag","multihoprag")]
for stem,dsn in BENCH:
    gtext=gtext_fn(dsn)
    top={qkey(json.loads(l)):json.loads(l) for l in open(pool_path(stem)) if l.strip()}
    pqp=f"results/perq/suite_proprag_{stem}_perq.jsonl"
    pq={json.loads(l)["qid"]:json.loads(l) for l in open(pqp)} if os.path.exists(pqp) else {}
    out=f"results/cache/overlap_{stem}.jsonl"; n=0
    with open(out,"w") as f:
        for qid,t in top.items():
            gold=set(t.get("gold") or [])
            if qid in pq: gold |= set(pq[qid].get("gold") or [])
            if not gold: continue
            q=t["question"]
            f.write(json.dumps({"qid":qid,"jac":{str(g):jac(q,gtext(g)) for g in sorted(gold)}})+"\n"); n+=1
    print(f"wrote {out} ({n} queries)")

# 2) MuSiQue hop-split cache (consumed by diag_hops)
if os.path.exists("data/musique.json"):
    corpus,by_text,by_title=D._load_corpus("musique")
    recs=json.load(open("data/musique.json"))
    out="results/cache/hopsplit_musique.jsonl"; n=0
    with open(out,"w") as f:
        for r in recs:
            paras=r.get("paragraphs",[]); hops=[]
            for step in r.get("question_decomposition",[]):
                idx=step.get("paragraph_support_idx")
                if idx is None or idx>=len(paras): hops.append([]); continue
                p=paras[idx]
                hops.append(sorted(D._match_gold(p.get("title",""),p.get("paragraph_text",""),
                                                 by_text,by_title)))
            f.write(json.dumps({"qid":r["id"],"hops":hops})+"\n"); n+=1
    print(f"wrote {out} ({n} queries)")
else:
    print("skip hopsplit (data/musique.json missing)")

# 3) dataset stats cache (consumed by build_paper_tables dataset_stats / Table 3)
META=[("musique","multi-hop","2-4"),("hotpotqa","multi-hop","2"),
      ("2wikimultihopqa","multi-hop","2/4"),("nq_rear","single-hop","1"),
      ("popqa","single-hop","1"),("multihoprag","news","-")]
stats={}
for name,typ,hops in META:
    try: ds=load_dataset(name)
    except Exception: print(f"skip stats {name} (data missing)"); continue
    stats[name]={"type":typ,"hops":hops,"n_q":len(ds.queries),"n_psg":len(ds.corpus),
                 "gold_per_q":float(np.mean([len(q.gold_pids) for q in ds.queries])) if ds.queries else 0.0}
with open("results/cache/dataset_stats.json","w") as f: json.dump(stats,f,indent=1)
print(f"wrote results/cache/dataset_stats.json ({len(stats)} benchmarks)")
