"""GB: Grounded Bridge Extraction. After decomposition, extract each hop's 'intermediate entity value'
*from the candidate texts* and state it explicitly (embed in CoT) -> use that entity to select the next-hop
bridge. Knowledge-free (extracted from candidates, not from knowledge), 1 call.
Compares A0 (plain) vs GB on the same query.
usage: grounded_bridge_rerank.py <top50.jsonl> <llm_url1> [llm_url2] <N>
"""
# PAPER: Method Stage 1 — GB chain tau (cited C(tau) + entities E(tau)); consumed by suite_qa.gbr
import sys, json, os
from concurrent.futures import ThreadPoolExecutor
from src.common.llm import LLMClient

args = sys.argv[1:]
inp = args[0]
urls = [a for a in args[1:] if a.startswith("http")]
rest = [a for a in args[1:] if not a.startswith("http")]
N = int(rest[0]); OUT = rest[1] if len(rest) > 1 else None
clients = [LLMClient(base_url=u, model=os.environ.get("LLM_MODEL","Qwen/Qwen2.5-14B-Instruct-AWQ"), temperature=0.0) for u in urls]
rows = [json.loads(l) for l in open(inp)][:N]

SYS = ("You select a SET of passages that TOGETHER provide all evidence to answer a MULTI-HOP question. "
       "Answering requires chaining facts ACROSS passages: one passage gives an intermediate entity/fact, "
       "and ANOTHER passage - which may NOT contain the question's keywords - provides the next step about "
       "that intermediate entity. Your job is COVERAGE: pick passages that cover EVERY reasoning step.")

def lines_of(cands): return [f"[{i+1}] {c['title']}: {c['text']}" for i, c in enumerate(cands)]

def prompt_plain(row):
    return (f"Question: {row['question']}\n\nCandidates:\n" + "\n".join(lines_of(row['cands'])) +
            "\n\nFirst decompose the question into the ordered reasoning steps. Then select the passage "
            "numbers providing evidence for EACH step (include bridge passages that continue the chain "
            'even without the question words). Select up to 5. Respond ONLY JSON: {"selected":[n,...]}')

def prompt_gb(row):
    return (f"Question: {row['question']}\n\nCandidates:\n" + "\n".join(lines_of(row['cands'])) +
            "\n\nSolve this as a CHAIN over the candidates (do NOT use outside knowledge; read values "
            "only from the candidate texts):\n"
            "1. Decompose the question into ordered hops.\n"
            "2. For the FIRST hop, find the candidate that answers it; write its number AND the "
            "intermediate ENTITY/VALUE you READ FROM that candidate. e.g. \"h1: [8] -> designer = Ralph Rapson\".\n"
            "3. For the NEXT hop, USE that intermediate entity to find the candidate that continues the "
            "chain. It may NOT contain the question's keywords - match on the intermediate entity instead. "
            "e.g. \"h2: [23] -> Ralph Rapson died in Minneapolis\".\n"
            "4. Continue hop by hop until the final answer is supported.\n"
            "Select the candidate numbers used across ALL hops (up to 5).\n"
            'Respond ONLY JSON: {"chain":["h1: [n] -> ...", "h2: [n] -> ..."], "selected":[n,...]}')

def pick(c, row, builder, mt=400, want_chain=False):
    cands = row['cands']; n = len(cands)
    try:
        o = c.chat_json([{"role": "system", "content": SYS}, {"role": "user", "content": builder(row)}], max_tokens=mt)
        sel = o.get("selected") if isinstance(o, dict) else o
        pids = list(dict.fromkeys(cands[k-1]['pid'] for k in sel if isinstance(k, int) and 1 <= k <= n))
        chain = o.get("chain") if isinstance(o, dict) else None
    except Exception:
        # Failed call: None (not []) so callers can record it as unmeasured.
        pids, chain = None, None
    return (pids, chain) if want_chain else pids

def densefill(seed, cands):
    out = list(seed); seen = set(out)
    for c in cands:
        if len(out) >= 5: break
        if c['pid'] not in seen: out.append(c['pid']); seen.add(c['pid'])
    return out[:5]

def work(arg):
    i, row = arg; c = clients[i % len(clients)]
    a0_pids = pick(c, row, prompt_plain, 400)
    A0 = densefill(a0_pids or [], row['cands'])
    gb_pids, chain = pick(c, row, prompt_gb, 600, want_chain=True)
    GB = densefill(gb_pids or [], row['cands'])
    return row, A0, GB, chain, a0_pids is not None

def r5(g, t): g = set(g); return len(g & set(t[:5])) / len(g) if g else 0
def full(g, t): g = set(g); return 1.0 if (g and len(g & set(t[:5])) == len(g)) else 0.0

fout = open(OUT, "w") if OUT else None
pR = pF = aR = aF = gR = gF = 0; n = 0; help = hurt = fhelp = fhurt = 0
with ThreadPoolExecutor(max_workers=8) as ex:
    for row, A0, GB, chain, a0_ok in ex.map(work, list(enumerate(rows))):
        n += 1; g = set(row['gold']); allp = [c['pid'] for c in row['cands']]
        pR += r5(g, allp); pF += full(g, allp)
        aR += r5(g, A0); aF += full(g, A0)
        gR += r5(g, GB); gF += full(g, GB)
        if r5(g, GB) > r5(g, A0) + 1e-9: help += 1
        elif r5(g, GB) < r5(g, A0) - 1e-9: hurt += 1
        if full(g, GB) > full(g, A0): fhelp += 1
        elif full(g, GB) < full(g, A0): fhurt += 1
        if fout:
            fout.write(json.dumps({"qid": row['qid'], "question": row['question'], "gold": sorted(g),
                                   "a0_top5": A0, "gb_top5": GB, "chain": chain, "a0_ok": a0_ok,
                                   "a0_r5": r5(g, A0), "gb_r5": r5(g, GB)}) + "\n")
if fout: fout.close()
print(f"\n=== GB(grounded bridge) vs A0(plain) vs PropRAG (n={n}) ===")
print(f"recall@5 : PropRAG {pR/n:.3f} | A0 {aR/n:.3f} | GB {gR/n:.3f}  (GB-A0 {gR/n-aR/n:+.3f}, help {help}/hurt {hurt})")
print(f"FULL-rec : PropRAG {pF/n:.3f} | A0 {aF/n:.3f} | GB {gF/n:.3f}  (GB-A0 {gF/n-aF/n:+.3f}, help {fhelp}/hurt {fhurt})")
