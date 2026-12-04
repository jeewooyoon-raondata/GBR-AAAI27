"""Diagnosis->remedy duo figure (Fig 2): combines invisibility and recovery
into one two-panel figure.
 (a) query-invisible gold is ranked deeper  -- 3 Wikipedia + MultiHop-RAG (news)
 (b) gold GBR recovers is more query-invisible than average -- 3 Wikipedia
Output: analysis/figures/figC1_merged.{pdf,png}
Run from repo root: python3 scripts/make_fig_c1_merged.py
(Needs the top-50 pools; see data/DATASETS.md. Reuses compute() from make_figures_c1.)
"""
# PAPER: Fig 2 (Diagnosis) -- merge of former invisibility + recovery panels
import sys, os
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from make_figures_c1 import compute, INVBENCH, BENCH, DISPLAY

plt.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42,"font.size": 13, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.dpi": 300})
OUT = "analysis/figures"; os.makedirs(OUT, exist_ok=True)

def main():
    inv, rec = compute()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.0, 4.5))

    # (a) invisibility: median rank by gold-query overlap tercile
    x = np.arange(len(INVBENCH)); w = 0.26
    labs = ["low overlap", "mid", "high overlap"]; cols = ["#c0392b", "#e0a33c", "#2ca25f"]
    for j in range(3):
        axa.bar(x + (j - 1) * w, [inv[b[0]][j] for b in INVBENCH], w, label=labs[j], color=cols[j])
    axa.set_xticks(x); axa.set_xticklabels([DISPLAY[b[0]] for b in INVBENCH], rotation=45, ha="right")
    axa.set_ylabel("median rank in pool (lower=better)")
    axa.set_title("(a) query-invisible gold is ranked deeper", fontsize=14, pad=16)
    for i, b in enumerate(INVBENCH):
        axa.text(i, max(inv[b[0]][:3]) + 0.15, f"r={inv[b[0]][3]:+.2f}", ha="center", fontsize=10, color="#555")
    axa.legend(fontsize=12); axa.invert_yaxis()

    # (b) recovery: overlap of GBR-recovered gold vs all gold
    x2 = np.arange(len(BENCH)); w2 = 0.35
    axb.bar(x2 - w2 / 2, [rec[b[0]][1] for b in BENCH], w2, label="all gold", color="#9e9e9e")
    axb.bar(x2 + w2 / 2, [rec[b[0]][0] for b in BENCH], w2, label="gold recovered by GBR", color="#2ca25f")
    axb.set_xticks(x2); axb.set_xticklabels([DISPLAY[b[0]] for b in BENCH], rotation=45, ha="right")
    axb.set_ylabel("median gold–query overlap (Jaccard)")
    axb.set_title("(b) GBR recovers the query-invisible gold", fontsize=14, pad=16)
    axb.legend(fontsize=12)

    fig.tight_layout()
    fig.savefig(f"{OUT}/figC1_merged.png", bbox_inches="tight")
    fig.savefig(f"{OUT}/figC1_merged.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved figC1_merged")
    print("inv:", {k: tuple(round(float(z), 2) for z in v) for k, v in inv.items()})
    print("rec:", {k: tuple(round(float(z), 3) for z in v) for k, v in rec.items()})

if __name__ == "__main__":
    main()
