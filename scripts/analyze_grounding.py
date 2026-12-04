"""What the grounding step recovers (chain -> resolve), Analysis section.
Isolates Stage 2 (LLM-free entity grounding) from Stage 1 (chaining) using the
mechanism-ablation per-query records, and quantifies that grounding fires rarely
but recovers exactly the most query-invisible bridge gold.

Two parts:
 (A) Recovery table (Table 11 / tab:grounding): fires% / +gold q / -gold q / net.
     Deterministic from frozen results/perq/abl_dense_*_perq.jsonl ONLY (no GPU,
     no benchmark corpora) -> reproducible in the release out of the box.
 (B) Invisibility of recovered gold + a worked example. Needs the benchmark corpora
     (load_dataset) and the top-50 pools for the query text, i.e. Stage-0 artifacts
     not shipped in the release; skipped with a note when they are absent.
"""
# PAPER: Analysis "What grounding recovers" paragraph + Appendix Table 11 (tab:grounding)
import json, os, re, sys
sys.path.insert(0, ".")
import numpy as np

PERQ = "results/perq"
BENCH = [("MuSiQue", "musique", "musique"),
         ("HotpotQA", "hotpot", "hotpotqa"),
         ("2Wiki", "2wiki", "2wikimultihopqa")]

STOP = set("the a an of to in on at and or for with by from as is are was were be been being this that these those it its his her their they them he she who whom which what when where how why does do did has have had will would can could may might not no".split())
def toks(s): return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if len(w) >= 3 and w not in STOP}
def jac(a, b):
    A, B = toks(a), toks(b)
    return len(A & B) / len(A | B) if (A or B) else 0.0


def recovery_table():
    """(A) chain->resolve recovery, from frozen abl perq alone."""
    print("#### Grounding step (chain -> resolve) on Dense  [Table 11 / tab:grounding]")
    print(f"  {'Benchmark':9} {'fires':>7} {'+gold q':>8} {'-gold q':>8} {'net gold':>9}")
    tot = dict(n=0, act=0, add=0, drop=0, rec=0, lost=0)
    for disp, stem, _ in BENCH:
        path = f"{PERQ}/abl_dense_{stem}_perq.jsonl"
        if not os.path.exists(path):
            print(f"  {disp:9}  MISSING ({path})"); continue
        b = dict(n=0, act=0, add=0, drop=0, rec=0, lost=0)
        for l in open(path):
            if not l.strip(): continue
            r = json.loads(l); gold = set(r["gold"])
            if not gold: continue
            ch = set(r["methods"]["chain"]["pids"][:5]); rs = set(r["methods"]["resolve"]["pids"][:5])
            b["n"] += 1
            if ch != rs: b["act"] += 1
            rec = gold & (rs - ch); lost = gold & (ch - rs)
            if rec: b["add"] += 1; b["rec"] += len(rec)
            if lost: b["drop"] += 1; b["lost"] += len(lost)
        for k in tot: tot[k] += b[k]
        print(f"  {disp:9} {100*b['act']/b['n']:6.1f}% {100*b['add']/b['n']:7.1f}% "
              f"{100*b['drop']/b['n']:7.1f}% {b['rec']-b['lost']:+8d}")
    n = tot["n"] or 1
    ratio = tot["add"] / max(tot["drop"], 1)
    print(f"  {'Overall':9} {100*tot['act']/n:6.1f}% {100*tot['add']/n:7.1f}% "
          f"{100*tot['drop']/n:7.1f}% {tot['rec']-tot['lost']:+8d}")
    print(f"  -> fires {100*tot['act']/n:.1f}%; adds:removes gold = {ratio:.1f}:1; "
          f"net +{tot['rec']-tot['lost']} gold over {tot['n']} queries")
    return tot


def _jac_of(stem, dsn):
    """(qid,g)->overlap: from corpus text when fetched, else the bundled cache; None if neither."""
    src = f"data/{dsn}_corpus.json"; top_path = f"results/top50_{stem}.jsonl"
    if os.path.exists(src) and os.path.exists(top_path):
        from src.common.data import load_dataset
        corpus = load_dataset(dsn).corpus
        gtext = lambda g: (corpus[g].title + ". " + corpus[g].text) if 0 <= g < len(corpus) else ""
        q_of = {}
        for l in open(top_path):
            d = json.loads(l); q_of[d.get("qid") or d.get("id")] = d["question"]
        return (lambda qid, g: jac(q_of.get(qid, ""), gtext(g))), gtext, q_of
    cachep = f"results/cache/overlap_{stem}.jsonl"
    if not os.path.exists(cachep):
        return None, None, None
    JC = {}
    for l in open(cachep):
        d = json.loads(l); JC[d["qid"]] = {int(k): v for k, v in d["jac"].items()}
    return (lambda qid, g: JC.get(qid, {}).get(g)), None, None


def invisibility():
    """(B) overlap of grounding-recovered gold vs all gold (+ one example when corpora fetched)."""
    rec_ov, all_ov, example = [], [], None
    for disp, stem, dsn in BENCH:
        abl_path = f"{PERQ}/abl_dense_{stem}_perq.jsonl"
        jj, gtext, q_of = _jac_of(stem, dsn)
        if jj is None or not os.path.exists(abl_path):
            print(f"\n#### Invisibility/example: SKIPPED ({disp}: needs data/{dsn}_corpus.json "
                  f"or the bundled results/cache/overlap_{stem}.jsonl)"); return
        for l in open(abl_path):
            if not l.strip(): continue
            r = json.loads(l); gold = set(r["gold"])
            if not gold: continue
            ch = set(r["methods"]["chain"]["pids"][:5]); rs = set(r["methods"]["resolve"]["pids"][:5])
            qid = r["qid"]
            for g in gold:
                ov = jj(qid, g)
                if ov is not None: all_ov.append(ov)
            for g in (gold & (rs - ch)):
                ov = jj(qid, g)
                if ov is None: continue
                rec_ov.append(ov)
                if example is None and gtext and stem == "musique" and ov < 0.02:
                    example = (q_of.get(qid, ""), gtext(g)[:90])
    print("\n#### Invisibility of grounding-recovered gold")
    print(f"  recovered-gold median query overlap = {np.median(rec_ov):.3f}  (n={len(rec_ov)})")
    print(f"  all-gold       median query overlap = {np.median(all_ov):.3f}  (n={len(all_ov)})")
    # Grounding disproportionately recovers query-invisible bridges (low query overlap).
    # Report the share of each population below an absolute "near-invisible" overlap cut.
    rec = np.asarray(rec_ov); allo = np.asarray(all_ov)
    print("  share below an absolute query-overlap cut (chaining cannot cite what retrieval hid):")
    print(f"  {'cut':>6}{'recovered':>12}{'all gold':>10}{'lift':>7}")
    for tau in (0.02, 0.05, 0.10):
        pr = 100 * (rec < tau).mean() if len(rec) else 0.0
        pa = 100 * (allo < tau).mean() if len(allo) else 0.0
        lift = pr / pa if pa else float('nan')
        print(f"  <{tau:>4.2f}{pr:11.1f}%{pa:9.1f}%{lift:6.1f}x")
    print("  -> grounding-recovered gold is far more likely to be query-invisible than gold at "
          "large: the LLM-free step targets exactly the bridges chaining cannot reach.")
    if example:
        print(f"  example: Q={example[0][:80]!r}\n           +gold={example[1]!r}")


if __name__ == "__main__":
    recovery_table()
    invisibility()
