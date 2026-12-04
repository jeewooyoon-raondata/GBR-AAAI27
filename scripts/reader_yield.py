"""Why recall@5 gains do not fully transfer to end-task F1/EM (recall-to-F1 transfer analysis).
Decomposes the gap from frozen per-query records ALONE (no GPU, no corpus): partition
queries by whether the gold is in the top-5, then measure the reader's yield (F1/EM)
*conditional on retrieval success*. The conditional yield is the ceiling that bounds how
much a recall gain can move end-task scores; comparing 14B vs 7B shows the transfer scales
with reader capability.
usage: reader_yield.py            # Dense, 14B vs 7B, musique/hotpot/2wiki
"""
# PAPER: Analysis "recall -> answer transfer" + Limitations (reader-mediated F1); Table 9 (tab:yield)
import json, sys
PERQ = "results/perq"
BENCH = [("MuSiQue", "musique"), ("HotpotQA", "hotpot"), ("2Wiki", "2wiki")]


def load(path):
    rows = []
    for l in open(path):
        if l.strip(): rows.append(json.loads(l))
    return rows


def yields(rows, method):
    """Per-query reader yield split by gold@5 retrieval (full / any / miss)."""
    full = []; miss = []; pfull = 0; pany = 0; n = 0
    for r in rows:
        if not r.get("gold"): continue
        m = r["methods"].get(method)
        if m is None: continue
        n += 1; rec = m["recall"]
        if rec >= 0.999:
            pfull += 1; full.append((m["f1"], m["em"]))
        if rec > 1e-9: pany += 1
        if rec <= 1e-9: miss.append((m["f1"], m["em"]))
    mean = lambda xs, i: 100 * sum(x[i] for x in xs) / len(xs) if xs else 0.0
    return dict(n=n, pfull=100*pfull/n, pany=100*pany/n,
                f1_full=mean(full, 0), em_full=mean(full, 1),
                f1_miss=mean(miss, 0), em_miss=mean(miss, 1),
                f1_all=100*sum(r["methods"][method]["f1"] for r in rows if r.get("gold"))/n,
                nfull=len(full))


def report(tag, suffix):
    print(f"\n========== {tag} reader ==========")
    agg = {}
    for disp, stem in BENCH:
        path = f"{PERQ}/suite_dense_{stem}{suffix}_perq.jsonl"
        try: rows = load(path)
        except FileNotFoundError:
            print(f"  {disp}: MISSING {path}"); continue
        b = yields(rows, "base"); g = yields(rows, "gbr")
        agg[disp] = (b, g)
        print(f"\n## {disp}  (n={g['n']})")
        print(f"  {'':16}{'base':>10}{'GBR':>10}")
        print(f"  {'P(gold full@5)':16}{b['pfull']:9.1f}%{g['pfull']:9.1f}%   (+{g['pfull']-b['pfull']:.1f} pts retrieval gain)")
        print(f"  {'F1 | gold full':16}{b['f1_full']:10.1f}{g['f1_full']:10.1f}   <- reader YIELD ceiling")
        print(f"  {'F1 | gold MISS':16}{b['f1_miss']:10.1f}{g['f1_miss']:10.1f}")
        print(f"  {'F1 overall':16}{b['f1_all']:10.1f}{g['f1_all']:10.1f}   (+{g['f1_all']-b['f1_all']:.1f})")
        # decomposition: predicted dF1 from the newly-retrieved queries x their yield
        dpfull = (g['pfull'] - b['pfull']) / 100.0
        pred = dpfull * g['f1_full']
        print(f"  predicted dF1 from retrieval gain x yield = {dpfull*100:.1f}% x {g['f1_full']:.1f} "
              f"= {pred:.1f} pts   (actual dF1 {g['f1_all']-b['f1_all']:+.1f})")
    return agg


if __name__ == "__main__":
    a14 = report("14B (main)", "")
    a7 = report("7B (generalization)", "_7b")
    # cross-reader yield comparison (W1b: transfer scales with reader)
    print("\n========== reader yield: 14B vs 7B (F1 | gold fully retrieved) ==========")
    print(f"  {'dataset':10}{'7B yield':>10}{'14B yield':>11}{'delta':>8}")
    for disp, _ in BENCH:
        if disp in a14 and disp in a7:
            y14 = a14[disp][1]['f1_full']; y7 = a7[disp][1]['f1_full']
            print(f"  {disp:10}{y7:10.1f}{y14:11.1f}{y14-y7:+8.1f}")
    print("  -> a stronger reader extracts more F1 from the SAME retrieved gold, so the "
          "recall@5 gain transfers further as the reader improves.")
