"""Two C1 diagnosis-quantification figures. Output analysis/figures/figC1*.png(+pdf)
 (a) invisibility: median rank of gold by gold-query lexical-overlap tercile (low-overlap gold sits deeper)
     -- 3 Wikipedia benchmarks + MultiHop-RAG (news) generalization.
 (b) recovery: overlap of gold recovered by GBR vs overlap of all gold (recovered gold is more invisible)
     -- 3 Wikipedia benchmarks only (where the bridge-entity mechanism applies precisely).
"""
# PAPER: Fig 2 (fig:c1: (a) overlap vs rank, (b) recovered-gold overlap)
import sys, json, re, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0,".")
from src.common.data import load_dataset
import os as _os
# Runs from the bundled overlap cache (results/cache/) when Stage-0 corpora are absent.
plt.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42,"font.size":11,"axes.grid":True,"grid.alpha":0.3,"savefig.dpi":300})
OUT="analysis/figures"; os.makedirs(OUT,exist_ok=True)
# (label, file-stem, dataset-name)
BENCH=[("musique","musique","musique"),("hotpot","hotpot","hotpotqa"),("2wiki","2wiki","2wikimultihopqa")]  # recovery: Wiki only
INVBENCH=BENCH+[("mhrag","multihoprag","multihoprag")]                                                       # invisibility: + news
WIKI={lab for lab,_,_ in BENCH}
DISPLAY={"musique":"MuSiQue","hotpot":"HotpotQA","2wiki":"2Wiki","mhrag":"MHRAG"}
STOP=set("the a an of to in on at and or for with by from as is are was were be been being this that these those it its his her their they them he she who whom which what when where how why does do did has have had will would can could may might not no".split())
def toks(s): return {w for w in re.findall(r"[a-z0-9]+",str(s).lower()) if len(w)>=3 and w not in STOP}
def jac(a,b):
    A,B=toks(a),toks(b); return len(A&B)/len(A|B) if (A or B) else 0.0
def corpus_accessor(dsn):
    if dsn=="multihoprag":
        cj=json.load(open("data/multihoprag_corpus.json"))
        return lambda g:(cj[g]["title"]+". "+cj[g]["text"]) if 0<=g<len(cj) else ""
    corpus=load_dataset(dsn).corpus
    return lambda g:(corpus[g].title+". "+corpus[g].text) if 0<=g<len(corpus) else ""
def jac_provider(stem,dsn):
    """j(qid,q,g) — from corpus text if fetched, else the bundled overlap cache (identical values)."""
    src="data/multihoprag_corpus.json" if dsn=="multihoprag" else f"data/{dsn}_corpus.json"
    if _os.path.exists(src):
        gtext=corpus_accessor(dsn)
        return lambda qid,q,g: jac(q,gtext(g))
    cachep=f"results/cache/overlap_{stem}.jsonl"
    if not _os.path.exists(cachep):
        import sys as _sys; _sys.exit(f"[fig_c1] need either {src} (data/DATASETS.md) or bundled {cachep}")
    JC={}
    for l in open(cachep):
        d=json.loads(l); JC[d["qid"]]={int(k):v for k,v in d["jac"].items()}
    return lambda qid,q,g: JC[qid][g]
def key(d): return d.get("qid") or d.get("id")

def compute():
    """Shared per-benchmark stats: inv = (med rank low/mid/high overlap, corr); rec = (recovered, all)."""
    inv={}; rec={}
    for lab,stem,dsn in INVBENCH:
        top={key(json.loads(l)):json.loads(l) for l in open(f"results/pools/top50_{stem}_slim.jsonl")}
        jj=jac_provider(stem,dsn)
        pq={json.loads(l)["qid"]:json.loads(l) for l in open(f"results/perq/suite_proprag_{stem}_perq.jsonl")}
        qids=[q for q in top if q in pq]
        jr=[]
        for qid in qids:
            t=top[qid]; gold=set(t["gold"]);
            if not gold: continue
            pos={p:i+1 for i,p in enumerate(c["pid"] for c in t["cands"])}; q=t["question"]
            for g in gold:
                if g in pos: jr.append((jj(qid,q,g),pos[g]))
        arr=np.array(jr); js,rk=arr[:,0],arr[:,1]; q1,q2=np.percentile(js,[33,66])
        inv[lab]=(np.median(rk[js<=q1]),np.median(rk[(js>q1)&(js<=q2)]),np.median(rk[js>q2]),np.corrcoef(js,rk)[0,1])
        if lab in WIKI:  # recovery: Wiki only (bridge-entity mechanism; MHRAG gold is multi-evidence)
            rj=[]; aj=[]
            for qid in qids:
                gold=set(pq[qid]['gold']);
                if not gold: continue
                q=top[qid]['question']; base5=set(pq[qid]['methods']['base']['pids'][:5]); gbr5=set(pq[qid]['methods']['gbr']['pids'][:5])
                for g in gold:
                    j=jj(qid,q,g); aj.append(j)
                    if g in gbr5 and g not in base5: rj.append(j)
            rec[lab]=(np.median(rj),np.median(aj))
    return inv, rec

# Fig 2 (fig:c1): invisibility (Wiki + news)
def fig_invisibility(inv):
    fig,ax=plt.subplots(figsize=(7,4))
    x=np.arange(len(INVBENCH)); w=0.26
    labs=["low overlap","mid","high overlap"]; cols=["#c0392b","#e0a33c","#2ca25f"]
    for j in range(3):
        ax.bar(x+(j-1)*w,[inv[b[0]][j] for b in INVBENCH],w,label=labs[j],color=cols[j])
    ax.set_xticks(x); ax.set_xticklabels([DISPLAY[b[0]] for b in INVBENCH]); ax.set_ylabel("median rank of gold in pool (lower=better)")
    ax.set_title("C1: query-invisible gold is ranked deeper")
    for i,b in enumerate(INVBENCH): ax.text(i,max(inv[b[0]][:3])+0.15,f"r={inv[b[0]][3]:+.2f}",ha="center",fontsize=9,color="#555")
    ax.legend(fontsize=9); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(f"{OUT}/figC1a_invisibility.png",bbox_inches="tight"); fig.savefig(f"{OUT}/figC1a_invisibility.pdf",bbox_inches="tight"); plt.close(fig)
    print("saved figC1a_invisibility (+mhrag)")
    print("inv:",{k:tuple(round(float(x),2) for x in v) for k,v in inv.items()})

# Fig 4 (fig:recov): recovery (Wiki only)
def fig_recovery(rec):
    fig,ax=plt.subplots(figsize=(6,4))
    x=np.arange(len(BENCH)); w=0.35
    ax.bar(x-w/2,[rec[b[0]][1] for b in BENCH],w,label="all gold",color="#9e9e9e")
    ax.bar(x+w/2,[rec[b[0]][0] for b in BENCH],w,label="gold recovered by GBR",color="#2ca25f")
    ax.set_xticks(x); ax.set_xticklabels([DISPLAY[b[0]] for b in BENCH]); ax.set_ylabel("median gold–query overlap (Jaccard)")
    ax.set_title("C1↔GBR: recovered gold is more query-invisible")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/figC1b_recovery.png",bbox_inches="tight"); fig.savefig(f"{OUT}/figC1b_recovery.pdf",bbox_inches="tight"); plt.close(fig)
    print("saved figC1b_recovery")
    print("rec:",{k:tuple(round(float(x),3) for x in v) for k,v in rec.items()})

def main():
    sel = sys.argv[sys.argv.index("--fig") + 1].split(",") if "--fig" in sys.argv else ["invisibility","recovery"]
    inv, rec = compute()
    if "invisibility" in sel: fig_invisibility(inv)
    if "recovery" in sel: fig_recovery(rec)

if __name__ == "__main__":
    main()
