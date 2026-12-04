"""Stage-2 (entity grounding / resolve) failure-funnel analysis on Dense.

For every gold passage missed by Stage-1 (chain top-5), attribute the miss to the
first blocking stage of the grounding mechanism:

  OUT_OF_POOL      gold not in top-50            -> no fixed-pool method can act
  NO_SLOT          chain cites >=5 passages       -> gsug is truncated by fill5
  ENTITY_NOT_NAMED no chain entity occurs in gold's NER set
      subsplit: TITLE_IN_CHAIN (gold title substring of chain text -> lost by
                NER/type/len/surface filters) vs NEVER_NAMED (LLM never wrote it)
  GATE_BLOCKED     matching chain entity exists but df(e) outside [1, theta=5]
  SLOT_LOST        gated entity matches gold, but the single a=1 insert slot went
                   to an earlier (retriever-order) matching passage
  RECOVERED        grounding actually inserted this gold (sanity vs resolve pids)

Also: counterfactual ceilings for alternatives
  U1 perfect-competition   drop gate + a=1 (insert every chain-entity match)
  U2 enumerate-from-picks  entities enumerated from cited passages' corpus-NER
                           (EnumGB-lite, still fixed pool) instead of chain text
  U3 U2 + no caps          U2 with unlimited inserts
"""
import json, os, pickle, re, sys
from collections import Counter, defaultdict
import spacy



DEGCAP, ADDCAP = 5, 1
BENCH = [("musique", "musique", "musique"),
         ("hotpot", "hotpot", "hotpotqa"),
         ("2wiki", "2wiki", "2wikimultihopqa")]

nlp = spacy.load("en_core_web_sm", disable=["lemmatizer", "parser"])
ENT = {"PERSON","ORG","GPE","LOC","WORK_OF_ART","FAC","EVENT","NORP","PRODUCT","LAW"}
_DATE = re.compile(r"^(january|february|march|april|may|june|july|august|september|october|november|december|\d[\d\s,]*)$")
def norm(s): return re.sub(r"\s+"," ",str(s).lower()).strip()
def ch_text(ch): return (" ".join(str(x) for x in ch) if isinstance(ch,list) else str(ch)) if ch else ""
def cited(ch,candp):
    o=[]
    for m in re.findall(r"\[(\d+)\]",ch_text(ch)):
        k=int(m)
        if 1<=k<=len(candp): o.append(candp[k-1])
    return list(dict.fromkeys(o))
def chain_ents(ch):
    txt=ch_text(ch); o=[]; seen=set()
    for e in nlp(txt).ents:
        t=norm(e.text)
        if e.label_ in ENT and len(t)>=4 and not _DATE.match(t) and t not in seen: seen.add(t); o.append(t)
    return o

def loadj(p): return {json.loads(l)["qid"]: json.loads(l) for l in open(p) if l.strip()}

GT = Counter()   # global funnel over gold-misses
GQ = Counter()   # global query-level stats
cited_hist = Counter()
recovered_check = Counter()
U = Counter()    # counterfactual recoveries (gold-passage level)
gate_df_blocked = Counter()  # df values of blocked entities

for stem, gbn, cache in BENCH:
    perq = loadj(f"results/perq/abl_dense_{stem}_perq.jsonl")
    gbd  = loadj(f"results/pools/gb_dense_{gbn}_1000.jsonl")
    top  = loadj(f"results/pools/top50_dense_{gbn}_slim.jsonl")
    pid2ents = pickle.load(open(f"results/corpus_ner_{cache}.pkl","rb"))
    df = Counter()
    for ents in pid2ents.values():
        for e in set(ents): df[e]+=1

    T = Counter(); Q = Counter(); Ub = Counter()
    for qid, r in perq.items():
        gold = set(r["gold"])
        if not gold or qid not in gbd or qid not in top: continue
        Q["n"] += 1
        candp = [c["pid"] for c in top[qid]["cands"]]
        chain = gbd[qid].get("chain")
        base = cited(chain, candp) or list(gbd[qid]["gb_top5"][:5])
        cited_hist[min(len(base),6)] += 1
        if len(base) >= 5: Q["no_slot_q"] += 1
        ch_pids = set(r["methods"]["chain"]["pids"][:5])
        rs_pids = set(r["methods"]["resolve"]["pids"][:5])
        ents = chain_ents(chain)
        gated = [e for e in ents if 1 <= df.get(e,0) <= DEGCAP]
        # who actually got the a=1 slot (replay of gbr())
        gsug=[]
        for p in candp:
            if p in base or p in gsug: continue
            if any(e in set(pid2ents.get(p,[])) for e in gated): gsug.append(p)
            if len(gsug)>=ADDCAP: break
        # entity pool for U2: corpus-NER of the cited/base passages themselves
        base_ents = set()
        for p in base[:5]:
            base_ents |= set(pid2ents.get(p, []))
        base_ents = {e for e in base_ents if 1 <= df.get(e,0) <= DEGCAP}

        missed = gold - ch_pids
        if not missed: Q["solved_by_chain"] += 1
        pool = set(candp)
        for g in missed:
            T["missed_gold"] += 1
            if g not in pool:
                T["OUT_OF_POOL"] += 1; continue
            gents = set(pid2ents.get(g, []))
            match = [e for e in ents if e in gents]
            gmatch = [e for e in match if 1 <= df.get(e,0) <= DEGCAP]
            # counterfactuals (independent of slot/order):
            if match: Ub["U1"] += 1
            if gents & base_ents: Ub["U2"] += 1
            if gents & {e for p in base[:5] for e in pid2ents.get(p,[])}: Ub["U3_nogate"] += 1
            # actual funnel, in mechanism order:
            if len(base) >= 5:
                T["NO_SLOT"] += 1
                T["NO_SLOT_wouldmatch"] += bool(gmatch); continue
            if not match:
                title = norm(top[qid]["cands"][candp.index(g)].get("title",""))
                if title and len(title)>=4 and title in norm(ch_text(chain)):
                    T["ENTITY_LOST_BY_FILTERS"] += 1
                else:
                    T["NEVER_NAMED"] += 1
                continue
            if not gmatch:
                T["GATE_BLOCKED"] += 1
                for e in match: gate_df_blocked[min(df.get(e,0),100)] += 1
                continue
            if g in rs_pids:
                T["RECOVERED"] += 1
            elif g in gsug:
                T["RECOVERED_but_dropped_by_fill"] += 1
            else:
                T["SLOT_LOST"] += 1
        # sanity: what resolve actually added
        added = (rs_pids - ch_pids) & gold
        recovered_check[stem] += len(added)
    print(f"\n=== {stem} (n={Q['n']}) ===")
    tm = T["missed_gold"] or 1
    for k in ["missed_gold","OUT_OF_POOL","NO_SLOT","NO_SLOT_wouldmatch","NEVER_NAMED",
              "ENTITY_LOST_BY_FILTERS","GATE_BLOCKED","SLOT_LOST","RECOVERED",
              "RECOVERED_but_dropped_by_fill"]:
        print(f"  {k:28} {T[k]:5d}  ({100*T[k]/tm:5.1f}% of missed)")
    print(f"  queries solved by chain      {Q['solved_by_chain']:5d} / {Q['n']}")
    print(f"  queries with no slot (|cited|>=5): {Q['no_slot_q']} ({100*Q['no_slot_q']/Q['n']:.1f}%)")
    print(f"  counterfactual recoverable: U1={Ub['U1']} U2={Ub['U2']} U3={Ub['U3_nogate']} "
          f"(vs actual RECOVERED={T['RECOVERED']}) of in-pool missed={tm-T['OUT_OF_POOL']}")
    for k in T: GT[k]+=T[k]
    for k in Q: GQ[k]+=Q[k]
    for k in Ub: U[k]+=Ub[k]

print("\n=== OVERALL (3 benchmarks, Dense) ===")
tm = GT["missed_gold"] or 1
for k in ["missed_gold","OUT_OF_POOL","NO_SLOT","NO_SLOT_wouldmatch","NEVER_NAMED",
          "ENTITY_LOST_BY_FILTERS","GATE_BLOCKED","SLOT_LOST","RECOVERED",
          "RECOVERED_but_dropped_by_fill"]:
    print(f"  {k:28} {GT[k]:5d}  ({100*GT[k]/tm:5.1f}%)")
print(f"  cited-count histogram (|cited| capped at 6): {dict(sorted(cited_hist.items()))}")
print(f"  actual resolve-added gold per bench: {dict(recovered_check)}")
inpool = tm - GT["OUT_OF_POOL"]
print(f"  in-pool missed gold: {inpool}")
print(f"  U1 perfect-competition (chain ents, no gate/cap): {U['U1']} ({100*U['U1']/inpool:.1f}% of in-pool)")
print(f"  U2 enumerate-from-picks (gated):                  {U['U2']} ({100*U['U2']/inpool:.1f}%)")
print(f"  U3 enumerate-from-picks (no gate):                {U['U3_nogate']} ({100*U['U3_nogate']/inpool:.1f}%)")
print(f"  gate-blocked entity df distribution (top10): {gate_df_blocked.most_common(10)}")
