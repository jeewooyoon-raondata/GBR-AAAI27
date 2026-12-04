"""Offline indexing for HippoRAG v1 (paper §2.3 + legacy code).

Per passage: NER -> OpenIE triples (2 LLM calls). Then build the phrase knowledge
graph (relation + synonymy edges), the phrase x passage count matrix, and e5
embeddings. Extractions stream to a resumable JSONL.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import scipy.sparse as sp
from tqdm import tqdm

from src.common.data import Passage
from src.retrievers.hipporag import prompts
from src.retrievers.hipporag.graph import (HippoIndex, build_synonymy,
                                           processing_phrases)


_ENT_KEYS = ("named_entities", "entities", "entity_list")
_ENT_ONE = ("entity", "name")


def _entities_from(obj) -> list[str]:
    """Robustly recover an entity-string list from whatever JSON shape the LLM emits:
    {"named_entities":[...]}, [...strings...], [{"entities":[...]}], [{"entity":..,"type":..}]."""
    out: list[str] = []

    def take(x):
        if isinstance(x, str) and x.strip():
            out.append(x.strip())

    def from_dict(d):
        for k in _ENT_KEYS:
            if isinstance(d.get(k), list):
                for e in d[k]:
                    take(e)
                return
        for k in _ENT_ONE:
            if isinstance(d.get(k), str):
                take(d[k]); return

    if isinstance(obj, dict):
        from_dict(obj)
    elif isinstance(obj, list):
        for it in obj:
            if isinstance(it, str):
                take(it)
            elif isinstance(it, dict):
                from_dict(it)
    return list(dict.fromkeys(out))


def _triples_from(obj) -> list[list]:
    """Recover [s,r,o] triples from {"triples":[[s,r,o]]} or [[s,r,o]] or
    [{"subject":..,"relation":..,"object":..}] / {head,relation,tail} / {s,r,o}."""
    items = obj.get("triples", []) if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
    triples = []
    for t in items:
        if isinstance(t, (list, tuple)) and len(t) == 3 and all(isinstance(x, str) for x in t):
            triples.append([t[0].strip(), t[1].strip(), t[2].strip()])
        elif isinstance(t, dict):
            for sk, rk, ok in (("subject", "relation", "object"), ("s", "r", "o"),
                               ("head", "relation", "tail"), ("subject", "predicate", "object")):
                if all(isinstance(t.get(k), str) for k in (sk, rk, ok)):
                    triples.append([t[sk].strip(), t[rk].strip(), t[ok].strip()]); break
    return triples


def _extract_one(llm, passage: Passage) -> dict:
    text = passage.as_text()
    ents = _entities_from(llm.chat_json(prompts.ner_messages(text), max_tokens=512))
    triples = []
    if ents:
        triples = _triples_from(llm.chat_json(prompts.openie_messages(text, ents), max_tokens=2048))
    return {"pid": passage.pid, "named_entities": ents, "triples": triples}


def run_extraction(llm, corpus: list[Passage], jsonl_path: str, workers: int = 8) -> None:
    done = set()
    if os.path.exists(jsonl_path):
        for line in open(jsonl_path):
            try:
                rec = json.loads(line)
            except Exception:
                continue
            # records written for a failed extraction carry an "error" field; do not
            # count them as done so the passage is retried on resume
            if "error" in rec:
                continue
            done.add(rec["pid"])
    todo = [p for p in corpus if p.pid not in done]
    if not todo:
        print(f"[hippo-index] extraction complete ({len(done)} passages)")
        return
    print(f"[hippo-index] extracting {len(todo)} passages ({len(done)} cached), workers={workers}")
    os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
    with open(jsonl_path, "a") as out, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_extract_one, llm, p): p for p in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="ner+openie"):
            p = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                rec = {"pid": p.pid, "named_entities": [], "triples": [], "error": str(e)}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()


def build_offline(corpus: list[Passage], cfg: dict, cache_path: str, llm) -> HippoIndex:
    hp = cfg["hipporag"]
    jsonl = os.path.join(cache_path, "extractions.jsonl")
    run_extraction(llm, corpus, jsonl, workers=cfg["llm"].get("extract_workers", 8))
    # build embedder only after the (long) extraction, to keep GPU free meanwhile
    from src.common.embedder import E5Embedder
    embedder = E5Embedder(**cfg["embedder"])

    recs = {}
    for line in open(jsonl):
        r = json.loads(line)
        recs[r["pid"]] = r

    # phrase vocabulary = normalized subjects/objects of all triples
    pid2phrase: dict[str, int] = {}
    phrases: list[str] = []

    def pid_of(raw: str) -> int | None:
        key = processing_phrases(raw)
        if not key:
            return None
        if key not in pid2phrase:
            pid2phrase[key] = len(phrases)
            phrases.append(key)
        return pid2phrase[key]

    rel_edges: dict[tuple, float] = {}
    rows, cols, vals = [], [], []      # doc_phrase COO (passage, phrase) counts
    for p in corpus:
        r = recs.get(p.pid)
        if not r:
            continue
        for s, _rel, o in r.get("triples", []):
            si, oi = pid_of(s), pid_of(o)
            for x in (si, oi):
                if x is not None:
                    rows.append(p.pid); cols.append(x); vals.append(1.0)
            if si is not None and oi is not None and si != oi:
                a, b = (si, oi) if si < oi else (oi, si)
                rel_edges[(a, b)] = rel_edges.get((a, b), 0.0) + 1.0

    n_ph = len(phrases)
    doc_phrase = sp.csr_matrix((vals, (rows, cols)), shape=(len(corpus), n_ph)) if rows \
        else sp.csr_matrix((len(corpus), n_ph))
    doc_phrase.sum_duplicates()
    print(f"[hippo-index] {n_ph} phrases, {len(rel_edges)} relation edges, "
          f"{int(doc_phrase.nnz)} phrase-passage links")

    print("[hippo-index] embedding phrases / passages ...")
    phrase_emb = embedder.encode_passages(phrases, show=True) if n_ph else \
        np.zeros((0, embedder.dim), np.float32)
    passage_emb = embedder.encode_passages([p.as_text() for p in corpus], show=True)

    print(f"[hippo-index] synonymy edges (tau={hp['tau_syn']}) ...")
    syn_edges = build_synonymy(phrases, phrase_emb, hp["tau_syn"])
    print(f"[hippo-index] {len(syn_edges)} synonymy edges")

    return HippoIndex(phrases=phrases, n_passages=len(corpus), doc_phrase=doc_phrase,
                      phrase_emb=phrase_emb, passage_emb=passage_emb,
                      rel_edges=rel_edges, syn_edges=syn_edges,
                      embedder_model=embedder.model_name)
