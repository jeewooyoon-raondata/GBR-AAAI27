"""Offline indexing for HippoRAG2 (OSU-NLP-Group/HippoRAG @main).

Per passage: NER -> OpenIE triples (2 LLM calls, identical prompts to v1; extraction is
reused from the v1 indexer and shares the SAME extractions.jsonl format, so a v1 cache
can be reused). Then build the combined phrase+passage graph, the fact (triple) embedding
store for query->fact retrieval, and e5 embeddings of phrases / passages / facts.
"""
from __future__ import annotations

import json
import os

import numpy as np

from src.common.data import Passage
from src.retrievers.hipporag.indexer import run_extraction  # reuse v1 NER+OpenIE extraction
from src.retrievers.hipporag2.graph import Hippo2Index, build_synonymy, processing_phrases


def _norm_triple(t: list) -> list | None:
    if not (isinstance(t, (list, tuple)) and len(t) == 3):
        return None
    s, p, o = (processing_phrases(str(x)) for x in t)
    if not s or not o:
        return None
    return [s, p, o]


def build_offline(corpus: list[Passage], cfg: dict, cache_path: str, llm) -> Hippo2Index:
    hp = cfg["hipporag2"]
    jsonl = os.path.join(cache_path, "extractions.jsonl")
    run_extraction(llm, corpus, jsonl, workers=cfg["llm"].get("extract_workers", 8))

    from src.common.embedder import E5Embedder
    embedder = E5Embedder(**cfg["embedder"])

    recs = {}
    for line in open(jsonl):
        r = json.loads(line)
        recs[r["pid"]] = r

    # --- phrase vocabulary, relation/context edges, facts, ent->chunks ---
    p2id: dict[str, int] = {}
    phrases: list[str] = []

    def pid_of(raw: str):
        key = processing_phrases(raw)
        if not key:
            return None
        if key not in p2id:
            p2id[key] = len(phrases)
            phrases.append(key)
        return p2id[key]

    rel_edges: dict[tuple, float] = {}
    ctx_edges: set[tuple] = set()
    ent_to_chunks: dict[int, set] = {}
    fact_seen: dict[tuple, int] = {}
    facts: list[list] = []
    fact_to_phrase: list[tuple] = []

    # passages are addressed by index 0..len(corpus)-1 (== pid for these datasets)
    pid_index = {p.pid: i for i, p in enumerate(corpus)}

    for p in corpus:
        r = recs.get(p.pid)
        if not r:
            continue
        ci = pid_index[p.pid]
        chunk_phrase_ids: set[int] = set()
        for raw_t in r.get("triples", []):
            t = _norm_triple(raw_t)
            if t is None:
                continue
            s, _pr, o = t
            si, oi = pid_of(s), pid_of(o)
            for x in (si, oi):
                if x is not None:
                    chunk_phrase_ids.add(x)
                    ent_to_chunks.setdefault(x, set()).add(ci)
            if si is not None and oi is not None and si != oi:
                a, b = (si, oi) if si < oi else (oi, si)
                rel_edges[(a, b)] = rel_edges.get((a, b), 0.0) + 1.0
            # unique fact
            ft = tuple(t)
            if ft not in fact_seen:
                fact_seen[ft] = len(facts)
                facts.append(list(t))
                fact_to_phrase.append((si, oi))
        for pid_ in chunk_phrase_ids:
            ctx_edges.add((ci, pid_))

    n_ph = len(phrases)
    print(f"[hippo2-index] {n_ph} phrases, {len(rel_edges)} relation edges, "
          f"{len(ctx_edges)} context edges, {len(facts)} facts")

    print("[hippo2-index] embedding phrases / passages / facts ...")
    phrase_emb = embedder.encode_passages(phrases, show=True) if n_ph else np.zeros((0, embedder.dim), np.float32)
    passage_emb = embedder.encode_passages([p.as_text() for p in corpus], show=True)
    fact_texts = [str(tuple(f)) for f in facts]                # str((s,p,o)) — matches original str(fact) on tuples
    fact_emb = embedder.encode_passages(fact_texts, show=True) if facts else np.zeros((0, embedder.dim), np.float32)

    print(f"[hippo2-index] synonymy edges (tau={hp['tau_syn']}) ...")
    syn_edges = build_synonymy(phrases, phrase_emb, hp["tau_syn"])
    print(f"[hippo2-index] {len(syn_edges)} synonymy edges")

    return Hippo2Index(
        phrases=phrases, n_passages=len(corpus), facts=facts, fact_to_phrase=fact_to_phrase,
        ent_to_chunks={k: sorted(v) for k, v in ent_to_chunks.items()},
        rel_edges=rel_edges, ctx_edges=sorted(ctx_edges), syn_edges=syn_edges,
        phrase_emb=phrase_emb, passage_emb=passage_emb, fact_emb=fact_emb,
        embedder_model=embedder.model_name,   # stamp encoder identity for cache validation
    )
