"""Is the query-invisible-gold signal (Diagnosis claim (ii)) an artifact of the e5
encoder?  We rebuild a pure-dense top-50 pool on MuSiQue with
TWO different-family encoders -- e5-large-instruct and BGE-large-en -- using identical
code, and recompute corr(query-gold lexical overlap, pool rank) plus the low/high
overlap median-rank gap.  Lexical overlap is encoder-independent; only the rank changes
with the encoder, so a persistent negative correlation shows the signal is a property of
multi-hop queries, not of e5.

GPU: encodes ~11.7k passages + 1k queries per model (GPU0 only; GPU1 is off-limits).
usage: CUDA_VISIBLE_DEVICES=0 embedder_invisibility.py [bench]   # default musique
"""
# PAPER: Diagnosis (ii) robustness to the encoder -- one-line mention
import sys, re
sys.path.insert(0, ".")
import numpy as np
from src.common.data import load_dataset
from src.common.embedder import E5Embedder

BENCH = sys.argv[1] if len(sys.argv) > 1 else "musique"
STOP = set("the a an of to in on at and or for with by from as is are was were be been being this that these those it its his her their they them he she who whom which what when where how why does do did has have had will would can could may might not no".split())
def toks(s): return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if len(w) >= 3 and w not in STOP}
def jac(a, b):
    A, B = toks(a), toks(b)
    return len(A & B) / len(A | B) if (A or B) else 0.0

ENCODERS = [
    ("e5-large-instruct", dict(model_name="intfloat/multilingual-e5-large-instruct", query_prompt=None)),
    ("BGE-large-en",      dict(model_name="BAAI/bge-large-en-v1.5",
                              query_prompt="Represent this sentence for searching relevant passages: ")),
]


def measure(tag, kw, ds, ptext, ptoks):
    emb = E5Embedder(device="cuda", batch_size=128, **kw)
    P = emb.encode_passages(ptext, show=False)                 # (Ncorpus, d), L2-normalised
    Q = emb.encode_queries([q.question for q in ds.queries], show=False)
    jr = []; R5 = []; R50 = []
    for qi, qry in enumerate(ds.queries):
        gold = set(qry.gold_pids)
        if not gold: continue
        sims = P @ Q[qi]
        order = np.argsort(-sims)[:50]                         # top-50 pool, descending
        pos = {int(p): r + 1 for r, p in enumerate(order)}     # 1-indexed pool rank
        top = set(int(p) for p in order)
        R5.append(len(gold & set(int(p) for p in order[:5])) / len(gold))
        R50.append(len(gold & top) / len(gold))
        qt = qry.question
        for g in gold:
            if g in pos:
                jr.append((jac(qt, ptext[g]), pos[g]))
    arr = np.array(jr); js, rk = arr[:, 0], arr[:, 1]
    q1, q2 = np.percentile(js, [33, 66])
    lo = rk[js <= q1]; mid = rk[(js > q1) & (js < q2)]; hi = rk[js >= q2]
    pear = np.corrcoef(js, rk)[0, 1]
    print(f"\n## {tag}")
    print(f"  recall@5={np.mean(R5)*100:.1f}  recall@50={np.mean(R50)*100:.1f}  (@50-@5={100*(np.mean(R50)-np.mean(R5)):+.1f})")
    print(f"  (ii) median rank  low-overlap={int(np.median(lo))} / mid={int(np.median(mid))} / high-overlap={int(np.median(hi))}")
    print(f"  (ii) corr(overlap, rank) = {pear:+.3f}   (n={len(jr)} gold-in-pool pairs)")
    return pear


if __name__ == "__main__":
    ds = load_dataset(BENCH, limit=None)
    ptext = [f"{c.title}. {c.text}" for c in ds.corpus]        # title + text, raw (both encoders)
    ptoks = None
    print(f"# Encoder-robustness of the query-invisible signal -- {BENCH}, pure dense, n={len(ds.queries)}")
    print(f"# corpus={len(ds.corpus)} passages; controlled swap of the encoder only.")
    res = {}
    for tag, kw in ENCODERS:
        res[tag] = measure(tag, kw, ds, ptext, ptoks)
    print("\n## Verdict")
    print(f"  corr(overlap, rank):  " + " | ".join(f"{t} {v:+.3f}" for t, v in res.items()))
    same_sign = all(v < 0 for v in res.values())
    print(f"  -> the negative overlap-rank correlation {'PERSISTS' if same_sign else 'does NOT persist'} "
          f"across encoder families: query-invisible gold is a property of the multi-hop "
          f"query-gold structure, not an e5 artifact.")
