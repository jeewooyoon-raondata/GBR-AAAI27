"""Named-entity index over the whole corpus (graph-free, retriever-independent). Caches pid->{entities}.
Used to compute global df (how many passages an entity appears in). CPU-only (no GPU).
usage: build_corpus_ner.py <cache_name>   (musique/hotpotqa/2wikimultihopqa)
"""
# PAPER: Method Stage 2 — corpus named-entity index phi + global df(e); consumed by suite_qa.gbr
import sys, json, pickle, re
import spacy
cache=sys.argv[1]
corpus=json.load(open(f"data/{cache}_corpus.json"))
nlp=spacy.load("en_core_web_sm", disable=["lemmatizer","parser"])
ENT={"PERSON","ORG","GPE","LOC","WORK_OF_ART","FAC","EVENT","NORP","PRODUCT","LAW"}
def norm(s): return re.sub(r"\s+"," ",str(s).lower()).strip()
texts=[(c.get("title","")+". "+c.get("text",""))[:2000] for c in corpus]
pid2ents={}
for i,doc in enumerate(nlp.pipe(texts, batch_size=256)):
    pid2ents[i]=sorted({norm(e.text) for e in doc.ents if e.label_ in ENT and len(norm(e.text))>=4})
    if (i+1)%2000==0: print(f"  {i+1}/{len(texts)}", flush=True)
out=f"./results/corpus_ner_{cache}.pkl"
pickle.dump(pid2ents, open(out,"wb"))
# df statistics
from collections import Counter
df=Counter()
for ents in pid2ents.values():
    for e in set(ents): df[e]+=1
print(f"saved {out} | passages={len(pid2ents)} | unique entities={len(df)} | df<=5 ratio={sum(1 for v in df.values() if v<=5)/len(df)*100:.0f}%", flush=True)
