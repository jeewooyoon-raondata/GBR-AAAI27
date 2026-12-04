"""Cache top-50 for an arbitrary retriever (for GB use). Auto import+build the module via cfg['retriever'].
usage: cache_top50_any.py <config> <N> <out.jsonl>
"""
# PAPER: Experiments Backbone — N=50 candidate pool for every retriever; feeds all rerankers
import sys, json, importlib
from src.common.data import load_dataset
from src.common.registry import build_retriever
from src.common.embedder import E5Embedder

cfg = json.load(open(sys.argv[1])); N = int(sys.argv[2]); out = sys.argv[3]
rname = cfg['retriever']; dsn = cfg['dataset']
importlib.import_module(f"src.retrievers.{rname}.retriever")   # trigger registration
corpus_raw = json.load(open(f"data/{dsn}_corpus.json"))
def title(i): return corpus_raw[i].get('title', '') if 0 <= i < len(corpus_raw) else ''
def text(i, n=200): return corpus_raw[i].get('text', '').replace('\n', ' ')[:n] if 0 <= i < len(corpus_raw) else ''

emb = E5Embedder(device='cuda')
ds = load_dataset(dsn)
r = build_retriever(rname, cfg, emb, None)
r.index(ds.corpus)
qg = {q.qid: set(q.gold_pids) for q in ds.queries}
fout = open(out, 'w')
for i, q in enumerate(ds.queries[:N]):
    ret = r.retrieve(q.question, top_k=50)
    rec = {"qid": q.qid, "question": q.question, "gold": sorted(qg[q.qid]),
           "cands": [{"pid": int(p), "title": title(p), "text": text(p)} for p in ret]}
    fout.write(json.dumps(rec) + "\n"); fout.flush()
    if (i + 1) % 100 == 0: print(f"  {i+1}/{N}", flush=True)
fout.close(); print(f"saved {out} ({rname}/{dsn})", flush=True)
