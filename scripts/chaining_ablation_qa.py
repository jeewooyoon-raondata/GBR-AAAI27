"""Chaining ablation: fix the pool (proprag top-50), compare only the selection mechanism in 3 stages.
  no_chain = SetR-exact IRI selection (no chaining)       [1 new LLM call]
  chain    = GB (bridge extraction + chaining)            [reuse gb dump]
  resolve  = GB + corpus-NER graph-free resolution        [reuse gb chain + corpus-NER]
Each variant reader -> recall@5/F1/EM. musique is broken down by hop depth (2/3/4).
usage: chaining_ablation_qa.py <bench> <dataset> <cache> <llm_url> <N> <out>
"""
# PAPER: Table 5 (mechanism ablation no-chain/chain/resolve) + Fig 3 (fig:hop, hop-depth)
import sys, json, re, pickle
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,".")
from src.common.data import load_dataset
from src.common.llm import LLMClient
from src.common.metrics import recall_at_k, qa_f1, qa_em, aggregate
from src.reader.qa import QAReader
import spacy

retr=sys.argv[1]; bench=sys.argv[2]; dataset=sys.argv[3]; cache=sys.argv[4]; url=sys.argv[5]; N=int(sys.argv[6]); OUT=sys.argv[7]
DEGCAP=5; ADDCAP=1
pfx="" if retr=="proprag" else f"{retr}_"
ds=load_dataset(dataset, limit=None); qmap={q.qid:q for q in ds.queries}; corpus=ds.corpus
def loadj(p): return {json.loads(l)["qid"]:json.loads(l) for l in open(p) if l.strip()}
top=loadj(f"results/top50_{pfx}{bench}.jsonl"); gbd=loadj(f"results/gb_{pfx}{bench}_1000.jsonl")
qids=[q for q in gbd if q in top and q in qmap][:N]
pid2ents=pickle.load(open(f"./results/corpus_ner_{cache}.pkl","rb"))
df=Counter()
for ents in pid2ents.values():
    for e in set(ents): df[e]+=1
nlp=spacy.load("en_core_web_sm", disable=["lemmatizer","parser"])
ENT={"PERSON","ORG","GPE","LOC","WORK_OF_ART","FAC","EVENT","NORP","PRODUCT","LAW"}
_DATE=re.compile(r"^(january|february|march|april|may|june|july|august|september|october|november|december|\d[\d\s,]*)$")
def norm(s): return re.sub(r"\s+"," ",str(s).lower()).strip()
def fill5(seed,cand):
    out=list(dict.fromkeys(seed)); seen=set(out)
    for p in cand:
        if len(out)>=5: break
        if p not in seen: out.append(p); seen.add(p)
    return out[:5]
# --- no_chain: SetR-exact IRI ---
SETR_SYS="You are RankLLM, an intelligent assistant that can rank and select passages based on their relevancy to the query."
llm=LLMClient(base_url=url, model="Qwen/Qwen2.5-14B-Instruct-AWQ", temperature=0.0)
reader=QAReader(llm, top_k=5)
def setr_select(question,cands):
    psg="\n".join(f"[{i+1}] {c['title']}: {c['text']}" for i,c in enumerate(cands)); n=len(cands)
    user=(f"{psg}\n\nQuery: {question}\nStep 1. Please list up the information requirements to answer the query. "
          "Step 2. for each requirement in Step 1, find the passages that has the information of the requirement. "
          "Step 3. Choose the passages that mostly covers clear and diverse informations to answer the query. "
          'Number of passages is unlimited.\nRespond ONLY JSON: {"selected":[n,...]}')
    try:
        o=llm.chat_json([{"role":"system","content":SETR_SYS},{"role":"user","content":user}],max_tokens=400)
        sel=(o.get("selected") if isinstance(o,dict) else o) or []
        pids=[cands[i-1]['pid'] for i in sel if isinstance(i,int) and 1<=i<=n]
    except Exception: pids=[]
    return fill5(pids,[c['pid'] for c in cands])
# --- resolve (corpus-NER) ---
def ch_text(ch): return (" ".join(str(x) for x in ch) if isinstance(ch,list) else str(ch)) if ch else ""
def cited(ch,cand):
    o=[]
    for m in re.findall(r"\[(\d+)\]",ch_text(ch)):
        k=int(m)
        if 1<=k<=len(cand): o.append(cand[k-1])
    return list(dict.fromkeys(o))
def chain_ents(ch):
    txt=ch_text(ch); o=[]; seen=set()
    for e in nlp(txt).ents:
        t=norm(e.text)
        if e.label_ in ENT and len(t)>=4 and not _DATE.match(t) and t not in seen: seen.add(t); o.append(t)
    return o
def resolve(cand, gb, chain):
    c=cited(chain,cand); base=c if c else list(gb)
    spec=[e for e in chain_ents(chain) if 1<=df.get(e,0)<=DEGCAP]
    gsug=[]
    for p in cand:
        if p in base or p in gsug: continue
        if any(e in set(pid2ents.get(p,[])) for e in spec): gsug.append(p)
        if len(gsug)>=ADDCAP: break
    return fill5(base+gsug, cand)
def rd(question,pids):
    try: return reader.answer(question,[corpus[p] for p in pids if 0<=p<len(corpus)])
    except Exception: return ""
def hop_of(qid):
    m=re.match(r"(\d)hop",qid); return m.group(1) if m else "-"
def work(qid):
    q=qmap[qid]; cands=top[qid]["cands"]; candp=[c["pid"] for c in cands]
    gb=gbd[qid]["gb_top5"][:5]; chain=gbd[qid].get("chain")
    variants={"no_chain":setr_select(q.question,cands), "chain":fill5(gb,candp),
              "resolve":resolve(candp, gb, chain)}
    o={"hop":hop_of(qid),"_qid":qid,"_gold":list(q.gold_pids),"_pids":{}}
    for name,pids in variants.items():
        ans=rd(q.question,pids)
        o[name]={"recall":recall_at_k(pids,q.gold_pids,5),"f1":qa_f1(ans,q.answers),"em":qa_em(ans,q.answers)}
        o["_pids"][name]=[int(p) for p in pids]
    return o
rows=[]
with ThreadPoolExecutor(max_workers=24) as ex:
    for i,r in enumerate(ex.map(work,qids)):
        rows.append(r)
        if (i+1)%200==0: print(f"  {bench} ...{i+1}/{len(qids)}", flush=True)
def agg(sub,m,k):
    xs=[r[m][k] for r in sub]; return aggregate(xs)*100 if xs else 0.0
def report(sub,label):
    print(f"--- {label} (n={len(sub)}) ---")
    for m in ["no_chain","chain","resolve"]:
        print(f"  {m:9}: recall@5 {agg(sub,m,'recall'):.1f} | F1 {agg(sub,m,'f1'):.1f} | EM {agg(sub,m,'em'):.1f}", flush=True)
print(f"\n=== {retr} {bench} chaining ablation (n={len(rows)}) ===")
report(rows,"overall")
byhop=defaultdict(list)
for r in rows: byhop[r["hop"]].append(r)
for h in ["2","3","4"]:
    if byhop.get(h): report(byhop[h], f"{h}-hop")
res={"bench":bench,"retriever":retr,"n":len(rows),
     "overall":{m:{"recall@5":agg(rows,m,'recall'),"F1":agg(rows,m,'f1'),"EM":agg(rows,m,'em')} for m in ["no_chain","chain","resolve"]},
     "by_hop":{h:{m:{"recall@5":agg(byhop[h],m,'recall'),"F1":agg(byhop[h],m,'f1'),"EM":agg(byhop[h],m,'em')} for m in ["no_chain","chain","resolve"]} for h in byhop if h!="-"}}
json.dump(res, open(OUT,"w"), indent=2)
PERQ=OUT[:-5]+"_perq.jsonl" if OUT.endswith(".json") else OUT+"_perq.jsonl"
with open(PERQ,"w") as fh:
    for r in rows:
        rec={"qid":r["_qid"],"hop":r["hop"],"gold":r["_gold"],
             "methods":{m:{"pids":r["_pids"][m],"recall":r[m]["recall"],"f1":r[m]["f1"],"em":r[m]["em"]} for m in ["no_chain","chain","resolve"]}}
        fh.write(json.dumps(rec)+"\n")
print(f"\nsaved {OUT} + {PERQ}", flush=True)
