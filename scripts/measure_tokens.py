"""Token/efficiency measurement (matches SetR §5.4). Reads actual LLM-call usage per rerank method from the server:
 reranker input(prompt_tokens) + output(completion_tokens) + #calls, plus reader(generator) input.
base/bge = 0 LLM rerank calls. usage: measure_tokens.py <retr> <bench> <dataset> <url> <N>

2026-07-06 fidelity fix: rerank/reader prompts are now the METHOD's exact prompts —
GB system+user verbatim from scripts/grounded_bridge_rerank.py (SYS / prompt_gb; keep in sync),
reader = src.reader.qa.QAReader message structure (QA_SYSTEM + one-shot turns), imported.
The previous version measured a shortened GB prompt (-165 prefill tokens) and a reader
without the one-shot demo; see analysis note in the paper Table 6 history.
"""
# PAPER: Table 6 (efficiency: per-query rerank in/out tokens; PropRAG/MuSiQue, n=150)
import sys, json
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,".")
from src.common.data import load_dataset
from src.reader.qa import QA_SYSTEM, _ONE_SHOT_INPUT, _ONE_SHOT_OUTPUT
from openai import OpenAI

retr=sys.argv[1]; bench=sys.argv[2]; dataset=sys.argv[3]; url=sys.argv[4]; N=int(sys.argv[5])
pfx="" if retr=="proprag" else f"{retr}_"
ds=load_dataset(dataset, limit=None); qmap={q.qid:q for q in ds.queries}; corpus=ds.corpus
def loadj(p): return {json.loads(l)["qid"]:json.loads(l) for l in open(p) if l.strip()}
top=loadj(f"results/top50_{pfx}{bench}.jsonl"); gbd=loadj(f"results/gb_{pfx}{bench}_1000.jsonl")
qids=[q for q in gbd if q in top and q in qmap][:N]
cli=OpenAI(base_url=url, api_key="x"); MODEL="Qwen/Qwen2.5-14B-Instruct-AWQ"

def usage(messages, mt):
    r=cli.chat.completions.create(model=MODEL, messages=messages, temperature=0, max_tokens=mt)
    return r.usage.prompt_tokens, r.usage.completion_tokens

RG_SYS="You are RankGPT, an intelligent assistant that can rank passages based on their relevancy to the query."
SETR_SYS="You are RankLLM, an intelligent assistant that can rank and select passages based on their relevancy to the query."
# verbatim copy of scripts/grounded_bridge_rerank.py SYS — keep in sync
GB_SYS=("You select a SET of passages that TOGETHER provide all evidence to answer a MULTI-HOP question. "
        "Answering requires chaining facts ACROSS passages: one passage gives an intermediate entity/fact, "
        "and ANOTHER passage - which may NOT contain the question's keywords - provides the next step about "
        "that intermediate entity. Your job is COVERAGE: pick passages that cover EVERY reasoning step.")
def lines(cands): return "\n".join(f"[{i+1}] {c['title']}: {c['text']}" for i,c in enumerate(cands))
def rg_u(q,cands):
    n=len(cands); return (f"I will provide you with {n} passages, each indicated by number identifier []. "
      f"Rank the passages based on their relevance to query: {q}.\n{lines(cands)}\n\nSearch Query: {q}.\n"
      f"Rank the {n} passages above based on their relevance to the search query. The output format should be [] > [], "
      "e.g., [1] > [2]. Only response the ranking results, do not say any word or explain.")
def setr_u(q,cands):
    return (f"{lines(cands)}\n\nQuery: {q}\nStep 1. Please list up the information requirements to answer the query. "
      "Step 2. for each requirement in Step 1, find the passages that has the information of the requirement. "
      "Step 3. Choose the passages that mostly covers clear and diverse informations to answer the query. "
      'Number of passages is unlimited.\nRespond ONLY JSON: {"selected":[n,...]}')
# verbatim copy of scripts/grounded_bridge_rerank.py prompt_gb — keep in sync
def gb_u(q,cands):
    return (f"Question: {q}\n\nCandidates:\n{lines(cands)}"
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
def reader_msgs(q,pids):
    docs="".join(f"Wikipedia Title: {corpus[p].title}\n{corpus[p].text}\n" for p in pids if 0<=p<len(corpus))
    user=f"{docs}\n\nQuestion: {q}\nThought: "
    return [{"role":"system","content":QA_SYSTEM},
            {"role":"user","content":_ONE_SHOT_INPUT},
            {"role":"assistant","content":_ONE_SHOT_OUTPUT},
            {"role":"user","content":user}]

def work(qid):
    q=qmap[qid].question; cands=top[qid]["cands"]; gb5=gbd[qid]["gb_top5"][:5]
    o={}
    o["rankgpt"]=usage([{"role":"system","content":RG_SYS},{"role":"user","content":rg_u(q,cands)}], 400)
    o["setr_zs"]=usage([{"role":"system","content":SETR_SYS},{"role":"user","content":setr_u(q,cands)}], 400)
    o["gbr"]=usage([{"role":"system","content":GB_SYS},{"role":"user","content":gb_u(q,cands)}], 400)
    o["reader"]=usage(reader_msgs(q,gb5), 512)
    return o
rows=[]
with ThreadPoolExecutor(max_workers=16) as ex:
    for i,r in enumerate(ex.map(work,qids)):
        rows.append(r)
        if (i+1)%50==0: print(f"  ...{i+1}/{len(qids)}",flush=True)
def mean(k,j): return sum(r[k][j] for r in rows)/len(rows)
print(f"\n=== token measurement {retr}/{bench} (n={len(rows)}) — per-query average, method-exact prompts ===")
print(f"{'method':10} {'rerank_in':>10} {'rerank_out':>11} {'reader_in':>10} {'LLM calls':>10}")
RD=mean("reader",0)
for m in ["base","bge","rankgpt","setr_zs","gbr"]:
    if m in ("base","bge"):
        print(f"{m:10} {0:>10} {0:>11} {RD:>10.0f} {('0 (CE)' if m=='bge' else '0'):>10}")
    else:
        print(f"{m:10} {mean(m,0):>10.0f} {mean(m,1):>11.0f} {RD:>10.0f} {1:>10}")
print(f"\nNote: reader_in is fixed at top-5 with the QAReader one-shot demo, identical across methods (~{RD:.0f}).")
print("base/bge make 0 LLM rerank calls.")
print("RankGPT assumes a single window (50); classic sliding window would make ⌈50/win⌉x calls.")
