"""Gate sensitivity of the grounding step (theta = df cap, a = insert cap).
Robustness question: are theta=5, a=1 brittle or corpus-size dependent? This sweep answers it.

The grounding step's *selection* is LLM-free, so recall@5 (the metric GBR moves) can be
recomputed deterministically for any (theta, a) from the FROZEN chain dump + corpus-NER
index + pools -- no GPU, no reader. This sweeps the gate and shows recall@5 sits on a wide
plateau (robust), and reports what fraction of the corpus df-distribution each theta admits
(the corpus-size handle behind the Limitations note).

Mirrors scripts/chaining_ablation_qa.py resolve() exactly; at (theta=5, a=1) it reproduces
the abl_dense resolve recall@5 (62.1 / 93.3 / 78.4).
usage: gate_sensitivity.py            # dense musique/hotpot/2wiki, N=1000
"""
# PAPER: Analysis / Limitations -- gate robustness; Appendix Table 12 (tab:gate)
import sys, json, re, pickle
from collections import Counter
sys.path.insert(0, ".")
# Gold labels come from the bundled slim pools; no corpus fetch needed.
from src.common.metrics import recall_at_k, aggregate
import spacy

BENCH = [("MuSiQue", "musique", "musique"),
         ("HotpotQA", "hotpot", "hotpotqa"),
         ("2Wiki", "2wiki", "2wikimultihopqa")]
THETAS = [2, 3, 5, 10, 20, 10**9]          # 10**9 == infinity (no upper gate)
ADDCAPS = [1, 2, 3]
N = 1000
nlp = spacy.load("en_core_web_sm", disable=["lemmatizer", "parser"])
ENT = {"PERSON","ORG","GPE","LOC","WORK_OF_ART","FAC","EVENT","NORP","PRODUCT","LAW"}
_DATE = re.compile(r"^(january|february|march|april|may|june|july|august|september|october|november|december|\d[\d\s,]*)$")
def norm(s): return re.sub(r"\s+", " ", str(s).lower()).strip()
def ch_text(ch): return (" ".join(str(x) for x in ch) if isinstance(ch, list) else str(ch)) if ch else ""
def cited(ch, cand):
    o = []
    for m in re.findall(r"\[(\d+)\]", ch_text(ch)):
        k = int(m)
        if 1 <= k <= len(cand): o.append(cand[k-1])
    return list(dict.fromkeys(o))
def chain_ents(ch):
    txt = ch_text(ch); o = []; seen = set()
    for e in nlp(txt).ents:
        t = norm(e.text)
        if e.label_ in ENT and len(t) >= 4 and not _DATE.match(t) and t not in seen:
            seen.add(t); o.append(t)
    return o
def fill5(seed, cand):
    out = list(dict.fromkeys(seed)); seen = set(out)
    for p in cand:
        if len(out) >= 5: break
        if p not in seen: out.append(p); seen.add(p)
    return out[:5]
def loadj(p): return {json.loads(l)["qid"]: json.loads(l) for l in open(p) if l.strip()}


def resolve_gated(cand, base, ents, df, pid2ents, theta, addcap):
    spec = [e for e in ents if 1 <= df.get(e, 0) <= theta]
    gsug = []
    for p in cand:
        if p in base or p in gsug: continue
        if any(e in set(pid2ents.get(p, [])) for e in spec): gsug.append(p)
        if len(gsug) >= addcap: break
    return fill5(base + gsug, cand)


def run_bench(disp, bench, cache):
    top = loadj(f"results/pools/top50_dense_{bench}_slim.jsonl")
    gbd = loadj(f"results/pools/gb_dense_{bench}_1000.jsonl")
    pid2ents = pickle.load(open(f"results/corpus_ner_{cache}.pkl", "rb"))
    df = Counter()
    for ents in pid2ents.values():
        for e in set(ents): df[e] += 1
    qids = [q for q in gbd if q in top][:N]
    # cache the per-query (cand pool, base set, chain entities, gold) once -- gate-independent
    pre = []
    for qid in qids:
        cands = top[qid]["cands"]; candp = [c["pid"] for c in cands]
        gb = gbd[qid]["gb_top5"][:5]; chain = gbd[qid].get("chain")
        c = cited(chain, candp); base = c if c else list(gb)
        pre.append((candp, base, chain_ents(chain), set(top[qid]["gold"])))
    # df-distribution context: share of corpus entities admitted by each theta (single-entity occurrences)
    vals = list(df.values()); tot = len(vals) or 1
    admit = {th: 100.0 * sum(1 for v in vals if 1 <= v <= th) / tot for th in THETAS}
    grid = {}
    for th in THETAS:
        for a in ADDCAPS:
            r5 = []
            for candp, base, ents, gold in pre:
                pids = resolve_gated(candp, base, ents, df, pid2ents, th, a)
                r5.append(recall_at_k(pids, gold, 5))
            grid[(th, a)] = aggregate(r5) * 100 if r5 else 0.0
    return grid, admit


def thlabel(th): return "inf" if th >= 10**9 else str(th)

if __name__ == "__main__":
    print("# Gate sensitivity of the grounding step -- recall@5 (LLM-free recompute, Dense, N=1000)")
    print("# Default gate = (theta=5, a=1). At default this reproduces abl_dense resolve recall@5.\n")
    all_grid = {}; all_admit = {}
    for disp, bench, cache in BENCH:
        grid, admit = run_bench(disp, bench, cache); all_grid[disp] = grid; all_admit[disp] = admit
        print(f"## {disp}")
        print("  a \\ theta " + "".join(f"{thlabel(th):>8}" for th in THETAS))
        for a in ADDCAPS:
            row = "".join(f"{grid[(th,a)]:8.1f}" for th in THETAS)
            star = "  <- default a=1" if a == 1 else ""
            print(f"  a={a}     {row}{star}")
        print("  corpus df admitted (% of distinct entities with 1<=df<=theta):")
        print("           " + "".join(f"{admit[th]:7.1f}%" for th in THETAS))
        g = grid; base = g[(5, 1)]
        span = max(g[(th, a)] for th in THETAS for a in ADDCAPS) - min(g[(th, a)] for th in THETAS for a in ADDCAPS)
        print(f"  -> default(5,1)={base:.1f}; full-grid span={span:.1f} pts\n")
    # overall plateau summary at the default a=1 across theta
    print("## Robustness summary (a=1 row, recall@5)")
    print(f"  {'theta':>8}" + "".join(f"{disp:>10}" for disp in all_grid))
    for th in THETAS:
        print(f"  {thlabel(th):>8}" + "".join(f"{all_grid[disp][(th,1)]:10.1f}" for disp in all_grid))
    deltas = []
    for disp in all_grid:
        row = [all_grid[disp][(th, 1)] for th in THETAS]
        deltas.append(max(row) - min(row))
    print(f"  -> recall@5 varies <= {max(deltas):.1f} pts across theta in [2, inf] at a=1 "
          f"(per-dataset spans: {', '.join(f'{d:.1f}' for d in deltas)})")
