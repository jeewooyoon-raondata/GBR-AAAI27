"""Convert MultiHopRAG into our format.
 - Split each article body into sentence-based ~256-word chunks (with title) -> multihoprag_corpus.json [{title,text,idx}]
 - Queries: gold_pids = chunks containing the evidence fact (verbatim match; fallback to all chunks of that article).
   Exclude null_query (no answer, 0 evidence) -> keep only inference/comparison/temporal.
 - multihoprag.json [{id,question,answer,answers,question_type,gold_pids}]
usage: build_multihoprag.py <src_dir> <out_dir>
"""
# PAPER: Table 3 (dataset stats) + all MultiHop-RAG cells (Tables 4,14) — builds 256-word chunked corpus & 2,255 queries
import sys, json, re
SRC=sys.argv[1]; OUT=sys.argv[2]
corpus_raw=json.load(open(f"{SRC}/corpus.json"))
queries=json.load(open(f"{SRC}/MultiHopRAG.json"))
def norm(s): return re.sub(r"\s+"," ",str(s).lower()).strip()
def sent_split(t): return [s for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
CHUNK=256
corpus=[]                      # [{title,text,idx}]
title2pids={}                  # title -> [pid...]
pid_norm=[]                    # pid -> normalized text
for art in corpus_raw:
    title=art["title"]; sents=sent_split(art["body"]); buf=[]; wc=0
    def flush():
        global buf,wc
        if not buf: return
        txt=" ".join(buf); pid=len(corpus)
        corpus.append({"title":title,"text":txt,"idx":pid})
        title2pids.setdefault(title,[]).append(pid); pid_norm.append(norm(txt))
        buf=[]; wc=0
    for s in sents:
        buf.append(s); wc+=len(s.split())
        if wc>=CHUNK: flush()
    flush()
print(f"corpus: {len(corpus_raw)} articles -> {len(corpus)} chunks")

recs=[]; miss=0; gold_counts=[]
for i,r in enumerate(queries):
    if r["question_type"]=="null_query": continue
    gp=set()
    for e in r["evidence_list"]:
        t=e["title"]; f=norm(e["fact"])[:80]; pids=title2pids.get(t,[])
        hit=[p for p in pids if f and f in pid_norm[p]]
        if hit: gp.update(hit)
        else: gp.update(pids); miss+=1     # fallback: whole article
    recs.append({"id":f"mhr_{i}","question":r["query"],"answer":r["answer"],
                 "answers":[r["answer"]],"question_type":r["question_type"],
                 "gold_pids":sorted(gp)})
    gold_counts.append(len(gp))
import statistics
print(f"queries: {len(recs)} (null excluded) | mean gold/query {statistics.mean(gold_counts):.1f} | fact fallback {miss} cases")
json.dump(corpus, open(f"{OUT}/multihoprag_corpus.json","w"))
json.dump(recs, open(f"{OUT}/multihoprag.json","w"))
print(f"saved {OUT}/multihoprag_corpus.json + multihoprag.json")
