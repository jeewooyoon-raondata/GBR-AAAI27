"""Unified baseline suite (consistent measurement of 5 methods over one retriever pool).
Methods: base(retriever top-5) / bge-reranker-large(CE) / RankGPT@14B(listwise) /
      SetR-ZS(exact IRI) / GBR(graph-free corpus-NER resolve). GB-core excluded.
Each method -> reader -> recall@5/F1/EM. Shares the prompts/selection logic of grounded_bridge_rerank.py.
usage: suite_qa.py <retr> <bench> <dataset> <cache> <llm_url> <N> <out> [degcap] [addcap]
"""
# PAPER: Tables 3 (main), 10 (single-hop), 8 (7B), 13 (MHRAG by type) — produces results/perq/suite_*_perq.jsonl (5 rerankers)
import sys, json, re, pickle, os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,".")
from src.common.data import load_dataset
from src.common.llm import LLMClient
from src.common.metrics import recall_at_k, qa_f1, qa_em, aggregate
from src.reader.qa import QAReader
from sentence_transformers import CrossEncoder
import spacy

retr=sys.argv[1]; bench=sys.argv[2]; dataset=sys.argv[3]; cache=sys.argv[4]; url=sys.argv[5]; N=int(sys.argv[6]); OUT=sys.argv[7]
DEGCAP=int(sys.argv[8]) if len(sys.argv)>8 else 5; ADDCAP=int(sys.argv[9]) if len(sys.argv)>9 else 1
pfx="" if retr=="proprag" else f"{retr}_"
ds=load_dataset(dataset, limit=None); qmap={q.qid:q for q in ds.queries}; corpus=ds.corpus
def loadj(p): return {json.loads(l)["qid"]:json.loads(l) for l in open(p) if l.strip()}
GB_SUFFIX=os.environ.get("GB_SUFFIX","_1000")
top=loadj(f"results/top50_{pfx}{bench}.jsonl"); gbd=loadj(f"results/gb_{pfx}{bench}{GB_SUFFIX}.jsonl")
qids=[q for q in gbd if q in top and q in qmap][:N]
print(f"[{retr}/{bench}] n={len(qids)} | assets loaded", flush=True)

# --- corpus-NER (for GBR resolve) ---
pid2ents=pickle.load(open(f"./results/corpus_ner_{cache}.pkl","rb"))
df=Counter()
for ents in pid2ents.values():
    for e in set(ents): df[e]+=1
nlp=spacy.load("en_core_web_sm", disable=["lemmatizer","parser"])
ENT={"PERSON","ORG","GPE","LOC","WORK_OF_ART","FAC","EVENT","NORP","PRODUCT","LAW"}
_DATE=re.compile(r"^(january|february|march|april|may|june|july|august|september|october|november|december|\d[\d\s,]*)$")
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

def fill5(pids, candp):
    out=list(dict.fromkeys(pids)); seen=set(out)
    for p in candp:
        if len(out)>=5: break
        if p not in seen: out.append(p); seen.add(p)
    return out[:5]

llm=LLMClient(base_url=url, model=os.environ.get("LLM_MODEL","Qwen/Qwen2.5-14B-Instruct-AWQ"), temperature=0.0)
reader=QAReader(llm, top_k=5)

RG_SYS="You are RankGPT, an intelligent assistant that can rank passages based on their relevancy to the query."
def rankgpt(question, cands, candp):
    n=len(cands)
    psg="\n".join(f"[{i+1}] {c['title']}: {c['text']}" for i,c in enumerate(cands))
    user=(f"I will provide you with {n} passages, each indicated by number identifier []. "
          f"Rank the passages based on their relevance to query: {question}.\n{psg}\n\n"
          f"Search Query: {question}.\nRank the {n} passages above based on their relevance to the search query. "
          "The output format should be [] > [], e.g., [1] > [2]. Only response the ranking results, "
          "do not say any word or explain.")
    try:
        out=llm.chat([{"role":"system","content":RG_SYS},{"role":"user","content":user}], max_tokens=400)
        ids=[int(x) for x in re.findall(r"\[(\d+)\]", out)]
        pids=[cands[i-1]['pid'] for i in ids if 1<=i<=n]
    except Exception: pids=[]
    return fill5(pids, candp)

SETR_SYS="You are RankLLM, an intelligent assistant that can rank and select passages based on their relevancy to the query."
def setr_zs(question, cands, candp):
    n=len(cands)
    psg="\n".join(f"[{i+1}] {c['title']}: {c['text']}" for i,c in enumerate(cands))
    user=(f"{psg}\n\nQuery: {question}\n"
          "Step 1. Please list up the information requirements to answer the query. "
          "Step 2. for each requirement in Step 1, find the passages that has the information of the requirement. "
          "Step 3. Choose the passages that mostly covers clear and diverse informations to answer the query. "
          'Number of passages is unlimited.\nRespond ONLY JSON: {"selected":[n,...]}')
    try:
        o=llm.chat_json([{"role":"system","content":SETR_SYS},{"role":"user","content":user}], max_tokens=400)
        sel=(o.get("selected") if isinstance(o,dict) else o) or []
        pids=[cands[i-1]['pid'] for i in sel if isinstance(i,int) and 1<=i<=n]
    except Exception: pids=[]
    return fill5(pids, candp)

def gbr(qid, candp):
    gb=gbd[qid]["gb_top5"][:5]; chain=gbd[qid].get("chain")
    c=cited(chain,candp); base=c if c else list(gb)
    spec=[e for e in chain_ents(chain) if 1<=df.get(e,0)<=DEGCAP]
    gsug=[]
    for p in candp:
        if p in base or p in gsug: continue
        if any(e in set(pid2ents.get(p,[])) for e in spec): gsug.append(p)
        if len(gsug)>=ADDCAP: break
    return fill5(base+gsug, candp)

# --- BGE CE rerank: per-query precompute (GPU batch) ---
print(f"[{retr}/{bench}] loading bge-reranker-large + CE scoring...", flush=True)
ce=CrossEncoder("BAAI/bge-reranker-large", max_length=512, device="cuda")
ce_top5={}
for qid in qids:
    cands=top[qid]["cands"]
    pairs=[(qmap[qid].question, (c.get("title","")+": "+c.get("text",""))[:2000]) for c in cands]
    scores=ce.predict(pairs, batch_size=128, show_progress_bar=False)
    order=sorted(range(len(cands)), key=lambda i:-scores[i])[:5]
    ce_top5[qid]=[cands[i]["pid"] for i in order]
print(f"[{retr}/{bench}] CE done, starting reader", flush=True)

def rd(question,pids):
    try: return reader.answer(question,[corpus[p] for p in pids if 0<=p<len(corpus)])
    except Exception: return ""
def hop_of(qid):
    m=re.match(r"(\d)hop",str(qid)); return m.group(1) if m else "-"
def work(qid):
    q=qmap[qid]; cands=top[qid]["cands"]; candp=[c["pid"] for c in cands]
    sel={"base":fill5([],candp), "bge":ce_top5[qid],
         "rankgpt":rankgpt(q.question,cands,candp), "setr_zs":setr_zs(q.question,cands,candp),
         "gbr":gbr(qid,candp)}
    o={"_qid":qid,"_gold":list(q.gold_pids),"_hop":hop_of(qid),"_pids":{}}
    for name,pids in sel.items():
        ans=rd(q.question,pids)
        o[name]={"recall":recall_at_k(pids,q.gold_pids,5),"f1":qa_f1(ans,q.answers),"em":qa_em(ans,q.answers)}
        o["_pids"][name]=[int(p) for p in pids]
    return o
rows=[]
with ThreadPoolExecutor(max_workers=24) as ex:
    for i,r in enumerate(ex.map(work,qids)):
        rows.append(r)
        if (i+1)%100==0: print(f"  {retr}/{bench} ...{i+1}/{len(qids)}", flush=True)
METHODS=["base","bge","rankgpt","setr_zs","gbr"]
def agg(m,k): return aggregate([r[m][k] for r in rows])*100
n=len(rows); res={"bench":bench,"retriever":retr,"n":n}
for m in METHODS: res[m]={"recall@5":agg(m,"recall"),"F1":agg(m,"f1"),"EM":agg(m,"em")}
print(f"\n=== {retr.upper()} {bench} suite (n={n}) ===")
for m in METHODS:
    print(f"{m:8}: recall@5 {res[m]['recall@5']:.1f} | F1 {res[m]['F1']:.1f} | EM {res[m]['EM']:.1f}", flush=True)
json.dump(res, open(OUT,"w"), indent=2)
# per-query dump (for significance / coverage / Hit@k / invisible-gold recovery analysis)
PERQ=OUT[:-5]+"_perq.jsonl" if OUT.endswith(".json") else OUT+"_perq.jsonl"
with open(PERQ,"w") as fh:
    for r in rows:
        rec={"qid":r["_qid"],"hop":r["_hop"],"gold":r["_gold"],
             "methods":{m:{"pids":r["_pids"][m],"recall":r[m]["recall"],"f1":r[m]["f1"],"em":r[m]["em"]} for m in METHODS}}
        fh.write(json.dumps(rec)+"\n")
print(f"saved {OUT} + {PERQ}", flush=True)
