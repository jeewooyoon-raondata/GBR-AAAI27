"""LLM-free beam search over proposition paths (PropRAG Section 5.3),
matching the reference graph_beam_search.py control flow.

A path is a dict {props: [proposition ids], score: float, syn: [synonym-partner
entity ids]}. Initialization scores propositions by query dot-product, keeps the
top-200, seeds the beam from the top-B and remembers the top-3 as parallel-reasoning
"jump points". Expansion adds propositions sharing an entity (or a synonym-linked
entity) with the terminal proposition, plus the jump points. Candidates are
pre-scored by the average member-proposition embedding; the top-M are re-scored by
re-encoding the concatenated path text; the top-B survive each depth.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def _avg_unit(path: list[int], prop_emb: np.ndarray) -> np.ndarray:
    v = prop_emb[path].mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def find_paths(q_emb: np.ndarray, pool_prop_ids: list[int], index, entity_to_props: dict,
               embedder, beam_width: int = 4, max_path_len: int = 3, rerank_m: int = 40,
               keep_initial: int = 3, init_pool: int = 200):
    """Return (paths, initial_paths). paths sorted by score desc; initial_paths are the
    top-B single-proposition anchors (used for Stage-2 exploration seeds)."""
    prop_emb = index.prop_emb
    props = index.propositions
    synonyms = index.synonyms
    if not pool_prop_ids:
        return [], []

    pool = np.asarray(pool_prop_ids)
    scores = prop_emb[pool] @ q_emb
    order = pool[np.argsort(scores)[::-1]]
    topN = order[:min(init_pool, len(order))]

    beam = [{"props": [int(p)], "score": float(prop_emb[p] @ q_emb), "syn": []} for p in topN]
    beam.sort(key=lambda x: x["score"], reverse=True)
    jump_points = [b["props"][0] for b in beam[:keep_initial]]
    beam = beam[:beam_width]
    initial_paths = [{"props": list(b["props"]), "score": b["score"], "syn": []} for b in beam]

    cand_set = set(int(x) for x in pool_prop_ids)
    all_paths = [dict(p) for p in beam]

    for _ in range(2, max_path_len + 1):
        new_paths = []
        for path in beam:
            terminal = path["props"][-1]
            on_path = set(path["props"])
            cand: dict[int, int | None] = {}   # prop id -> synonym partner entity (or None)
            for e in props[terminal].ent_ids:
                for pj in entity_to_props.get(e, ()):          # shared-entity links
                    if pj in cand_set and pj not in on_path:
                        cand.setdefault(pj, None)
                for syn in synonyms.get(e, ()):                # synonym-entity links
                    for pj in entity_to_props.get(syn, ()):
                        if pj in cand_set and pj not in on_path:
                            cand[pj] = syn
            for pj in jump_points:                             # parallel-reasoning jumps
                if pj not in on_path:
                    cand.setdefault(pj, None)
            for pj, syn in cand.items():
                new_paths.append({"props": path["props"] + [int(pj)], "score": 0.0,
                                  "syn": path["syn"] + ([int(syn)] if syn is not None else [])})
        if not new_paths:
            break
        # preliminary average-embedding score, keep top-M
        prelim = np.array([float(_avg_unit(p["props"], prop_emb) @ q_emb) for p in new_paths])
        keep = np.argsort(prelim)[::-1][:rerank_m]
        sel = [new_paths[i] for i in keep]
        # precise re-rank: re-encode concatenated proposition text
        texts = [" ".join(props[i].text for i in p["props"]) for p in sel]
        precise = embedder.encode_passages(texts) @ q_emb
        for p, s in zip(sel, precise.tolist()):
            p["score"] = float(s)
        sel.sort(key=lambda x: x["score"], reverse=True)
        beam = sel[:beam_width]
        all_paths.extend(dict(p) for p in beam)
        if not beam:
            break

    best: dict[tuple, dict] = {}
    for p in all_paths:
        k = tuple(p["props"])
        if k not in best or p["score"] > best[k]["score"]:
            best[k] = p
    paths = sorted(best.values(), key=lambda x: x["score"], reverse=True)
    return paths, initial_paths


def entities_from_paths(paths: list[dict], index) -> list[tuple[int, list[float]]]:
    """Entity -> list of path scores it appears in (+ synonym-connection boost).
    Sorted by sum(scores) desc; caller slices and aggregates (sum or max)."""
    es: dict[int, list[float]] = defaultdict(list)
    for p in paths:
        for pi in p["props"]:
            for e in index.propositions[pi].ent_ids:
                es[e].append(p["score"])
        for e in p.get("syn", []):                 # synonym connection boost
            es[e].append(p["score"])
    return sorted(es.items(), key=lambda x: sum(x[1]), reverse=True)
