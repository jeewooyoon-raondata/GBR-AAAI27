"""Generate paper figures. Output analysis/figures/*.png(+pdf).
 Fig3 (fig:hop, Appendix D): chaining ablation by hop depth (dense musique, QA F1 line)
 Fig4 (fig:forest, Appendix G): forest plot — Δrecall@5 (GBR−SetR-ZS) per cell, 95% CI (bootstrap)
"""
# PAPER: Fig 3 (fig:hop, Appendix D) + Fig 4 (fig:forest, Appendix G)
import sys, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42,"font.size":11,"axes.grid":True,
                     "grid.alpha":0.3,"figure.dpi":150,"savefig.dpi":300})
OUT="analysis/figures"; os.makedirs(OUT,exist_ok=True)
RNG=np.random.default_rng(7)
RET=["proprag","dense","hoprag","hipporag2"]; BEN=["musique","hotpot","2wiki"]
RETDISP={"proprag":"PropRAG","dense":"Dense","hoprag":"HopRAG","hipporag2":"HippoRAG2"}
BENDISP={"musique":"MuSiQue","hotpot":"HotpotQA","2wiki":"2Wiki","multihoprag":"MultiHop-RAG"}
def perq(r,b): return [json.loads(l) for l in open(f"results/perq/suite_{r}_{b}_perq.jsonl")]

def save(fig,name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png",bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.pdf",bbox_inches="tight")
    plt.close(fig); print("saved",name)

# Fig 3 (fig:hop): chaining ablation hop-depth (dense musique) — from frozen per-query file
def fig_hop():
    rows=[json.loads(l) for l in open("results/perq/abl_dense_musique_perq.jsonl") if l.strip()]
    hops=["2","3","4"]
    def f1(h,m):
        sub=[r for r in rows if str(r.get("hop"))==h]
        return np.mean([r["methods"][m]["f1"] for r in sub])*100
    fig,ax=plt.subplots(figsize=(5,3.8))
    for m,c,lab in [("no_chain","#888","SetR-style selection"),("resolve","#2ca25f","GBR (full)")]:
        ax.plot(hops,[f1(h,m) for h in hops],"o-",color=c,label=lab,lw=2)
    ax.set_xlabel("# hops (MuSiQue)"); ax.set_ylabel("QA F1"); ax.set_title("GBR vs SetR-style by hop depth (Dense)")
    ax.legend(fontsize=9)
    save(fig,"fig3_hopdepth")

# Fig 5 (fig:forest): forest plot Δrecall@5 (GBR - SetR-ZS) per cell, bootstrap 95% CI
def fig_forest():
    cells=[];
    for r in RET:
        for b in BEN+["multihoprag"]:
            rows=perq(r,b)
            d=np.array([x["methods"]["gbr"]["recall"] for x in rows])-np.array([x["methods"]["setr_zs"]["recall"] for x in rows])
            n=len(d); m=d[RNG.integers(0,n,(5000,n))].mean(axis=1)*100
            cells.append((f"{RETDISP[r]}/{BENDISP[b]}", d.mean()*100, np.percentile(m,2.5),np.percentile(m,97.5)))
    cells.reverse()
    fig,ax=plt.subplots(figsize=(5.5,7.2))
    y=np.arange(len(cells))
    for i,(lab,mu,lo,hi) in enumerate(cells):
        ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt="o",color="#2ca25f",capsize=3)
    ax.axvline(0,color="k",lw=0.8,ls="--")
    ax.set_yticks(y); ax.set_yticklabels([c[0] for c in cells],fontsize=8)
    ax.set_xlabel("Δ recall@5 (GBR − SetR-ZS), 95% CI"); ax.set_title("GBR vs SetR-ZS per cell")
    save(fig,"fig4_forest")

FIGS = {"hop": fig_hop, "forest": fig_forest}   # Fig 3 (fig:hop) / Fig 5 (fig:forest)

def main():
    sel = sys.argv[sys.argv.index("--fig") + 1].split(",") if "--fig" in sys.argv else list(FIGS)
    for k in sel:
        if k not in FIGS:
            print("unknown fig", k, "-- choose from", list(FIGS)); continue
        try: FIGS[k]()
        except Exception as e: print("FAIL", k, e)
    print("done →", OUT)

if __name__ == "__main__":
    main()
