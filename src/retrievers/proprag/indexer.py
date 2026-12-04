"""Offline indexing for PropRAG (paper Section 5.1, Appendix A.1/A.3).

For every corpus passage the LLM is called twice:
  1. entity extraction      (prompts.entity_messages)
  2. proposition extraction  (prompts.proposition_messages, constrained to step-1 entities)

Raw extractions are streamed to ``extractions.jsonl`` so the (slow) LLM pass is
resumable. The proposition graph and e5 node embeddings are then built and cached.
All artifacts live under ``{cache_dir}/{dataset}/``.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

from src.common.data import Passage
from src.retrievers.proprag import prompts
from src.retrievers.proprag.graph import (PropIndex, Proposition, build_graph,
                                          normalize_entity)


def _extract_one(llm, passage: Passage) -> dict:
    """Return {pid, entities:[str], propositions:[{text, entities:[str]}]} for one passage."""
    text = passage.as_text()
    ent_obj = llm.chat_json(prompts.entity_messages(text), max_tokens=1024)
    raw = []
    if isinstance(ent_obj, dict):
        raw = ent_obj.get("entities") or ent_obj.get("named_entities") or []  # ner_expanded -> "entities"
    elif isinstance(ent_obj, list):
        raw = ent_obj
    entities = [e for e in raw if isinstance(e, str) and e.strip()]
    entities = list(dict.fromkeys(entities))  # dedupe, keep order
    props = []
    if entities:
        prop_obj = llm.chat_json(prompts.proposition_messages(text, entities), max_tokens=2048)
        items = prop_obj.get("propositions", []) if isinstance(prop_obj, dict) else (
            prop_obj if isinstance(prop_obj, list) else [])
        for it in items:
            if isinstance(it, dict) and isinstance(it.get("text"), str) and it["text"].strip():
                ents = [e for e in it.get("entities", []) if isinstance(e, str) and e.strip()]
                props.append({"text": it["text"].strip(), "entities": ents})
    # fallback: no propositions -> represent the passage by its own text as one proposition
    if not props:
        props = [{"text": text, "entities": entities}]
    return {"pid": passage.pid, "entities": entities, "propositions": props}


def run_extraction(llm, corpus: list[Passage], jsonl_path: str, workers: int = 8) -> None:
    done = set()
    if os.path.exists(jsonl_path):
        with open(jsonl_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception as e:  # noqa: BLE001
                    print(f"[index] skipping unparseable extraction line: {e}", file=sys.stderr)
                    continue
                # records that recorded an extraction FAILURE are retried, not skipped
                if "error" in rec:
                    continue
                done.add(rec["pid"])
    todo = [p for p in corpus if p.pid not in done]
    if not todo:
        print(f"[index] extraction already complete ({len(done)} passages)")
        return
    print(f"[index] extracting {len(todo)} passages ({len(done)} cached), workers={workers}")
    os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
    with open(jsonl_path, "a") as out, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_extract_one, llm, p): p for p in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="extract"):
            p = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"[index] extraction failed for pid={p.pid}: {e}", file=sys.stderr)
                rec = {"pid": p.pid, "entities": [], "propositions":
                       [{"text": p.as_text(), "entities": []}], "error": str(e)}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()


def build_index(corpus: list[Passage], jsonl_path: str, embedder, tau_syn: float) -> PropIndex:
    """Assemble PropIndex from cached extractions + e5 embeddings."""
    # load extractions ordered by pid
    recs = {}
    with open(jsonl_path) as f:
        for line in f:
            r = json.loads(line)
            recs[r["pid"]] = r

    # global entity vocabulary (union of entity- and proposition-mentioned entities)
    ent_id: dict[str, int] = {}
    entities: list[str] = []

    def eid(raw: str) -> int:
        key = normalize_entity(raw)
        if key not in ent_id:
            ent_id[key] = len(entities)
            entities.append(raw.strip())  # display form = first seen
        return ent_id[key]

    propositions: list[Proposition] = []
    for p in corpus:
        r = recs.get(p.pid)
        if r is None:
            continue
        for e in r.get("entities", []):
            eid(e)
        for pr in r["propositions"]:
            ids = sorted({eid(e) for e in pr.get("entities", []) if normalize_entity(e)})
            propositions.append(Proposition(text=pr["text"], ent_ids=ids, pid=p.pid))

    print(f"[index] {len(entities)} entities, {len(propositions)} propositions, "
          f"{len(corpus)} passages")

    # embeddings (all encoded as raw text with e5 passage encoding)
    print("[index] embedding entities / propositions / passages ...")
    entity_emb = embedder.encode_passages(entities, show=True) if entities else \
        np.zeros((0, embedder.dim), np.float32)
    prop_emb = embedder.encode_passages([pr.text for pr in propositions], show=True)
    passage_emb = embedder.encode_passages([p.as_text() for p in corpus], show=True)

    print(f"[index] building graph (tau_syn={tau_syn}) ...")
    adj, synonyms, ent_passages = build_graph(entities, propositions, len(corpus),
                                              entity_emb, tau_syn)
    print(f"[index] graph: {adj.shape[0]} nodes, {adj.nnz // 2} undirected edges, "
          f"{sum(len(v) for v in synonyms.values()) // 2} synonym pairs")
    return PropIndex(entities=entities, propositions=propositions, n_passages=len(corpus),
                     adj=adj, entity_emb=entity_emb, prop_emb=prop_emb,
                     passage_emb=passage_emb, synonyms=synonyms, ent_passages=ent_passages,
                     embedder_model=getattr(embedder, "model_name", None))
