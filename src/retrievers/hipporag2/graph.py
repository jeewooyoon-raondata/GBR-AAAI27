"""HippoRAG2 knowledge-graph container (OSU-NLP-Group/HippoRAG @main).

Unlike v1 (phrase-only graph + a separate phrase->passage matrix), HippoRAG2 puts
**passage nodes INTO the graph** (dense-sparse integration). One undirected weighted
igraph with two vertex blocks:
  vertices [0 .. n_phrases)                 = phrase nodes
  vertices [n_phrases .. n_phrases+n_pass)  = passage nodes
Edges (all carry attribute 'weight'):
  - relation edge : phrase<->phrase, weight = #triples linking the pair (co-occurrence)
  - synonym edge  : phrase<->phrase, weight = cosine similarity (>= tau)
  - context edge  : passage<->phrase, weight = 1.0  ("contains")
Facts (triples) are NOT graph vertices; they are embedded separately for query->fact
retrieval and map to their subject/object phrase ids.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

# phrase normalization identical to v1 / legacy `processing_phrases`
from src.retrievers.hipporag.graph import processing_phrases, build_synonymy  # noqa: F401


@dataclass
class Hippo2Index:
    phrases: list[str]                 # normalized phrase strings; idx == phrase node id
    n_passages: int
    facts: list[list]                  # [[s,p,o], ...] normalized; idx == fact id
    fact_to_phrase: list[tuple]        # fact id -> (subj_phrase_id|None, obj_phrase_id|None)
    ent_to_chunks: dict[int, list]     # phrase id -> sorted list of passage ids containing it
    rel_edges: dict[tuple, float]      # (a,b) a<b -> co-occurrence count   (phrase-phrase)
    ctx_edges: list[tuple]             # (passage_id, phrase_id) context edges (weight 1.0)
    syn_edges: dict[tuple, float]      # (a,b) a<b -> cosine sim             (phrase-phrase)
    phrase_emb: np.ndarray             # (n_phrases, d)
    passage_emb: np.ndarray            # (n_passages, d)
    fact_emb: np.ndarray               # (n_facts, d)  embed of str([s,p,o])
    embedder_model: str | None = None  # encoder identity stamp (None for legacy caches)

    @property
    def n_phrases(self) -> int:
        return len(self.phrases)

    # ---- persistence ----
    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "phrase_emb.npy"), self.phrase_emb)
        np.save(os.path.join(path, "passage_emb.npy"), self.passage_emb)
        np.save(os.path.join(path, "fact_emb.npy"), self.fact_emb)
        meta = {
            "phrases": self.phrases,
            "n_passages": self.n_passages,
            "facts": self.facts,
            "fact_to_phrase": self.fact_to_phrase,
            "ent_to_chunks": {str(k): v for k, v in self.ent_to_chunks.items()},
            "rel_edges": {f"{a},{b}": w for (a, b), w in self.rel_edges.items()},
            "ctx_edges": [[p, e] for (p, e) in self.ctx_edges],
            "syn_edges": {f"{a},{b}": w for (a, b), w in self.syn_edges.items()},
            "embedder_model": self.embedder_model,   # encoder identity stamp (cache validation)
        }
        json.dump(meta, open(os.path.join(path, "meta.json"), "w"), ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Hippo2Index":
        meta = json.load(open(os.path.join(path, "meta.json")))
        def _edges(d):
            return {tuple(int(x) for x in k.split(",")): float(w) for k, w in d.items()}
        phrases = meta["phrases"]
        facts = meta["facts"]
        n_passages = meta["n_passages"]
        phrase_emb = np.load(os.path.join(path, "phrase_emb.npy"))
        passage_emb = np.load(os.path.join(path, "passage_emb.npy"))
        fact_emb = np.load(os.path.join(path, "fact_emb.npy"))
        # defensive shape asserts: embedding rows must line up with their object counts
        assert phrase_emb.shape[0] == len(phrases), \
            f"phrase_emb rows {phrase_emb.shape[0]} != n_phrases {len(phrases)}"
        assert fact_emb.shape[0] == len(facts), \
            f"fact_emb rows {fact_emb.shape[0]} != n_facts {len(facts)}"
        assert passage_emb.shape[0] == n_passages, \
            f"passage_emb rows {passage_emb.shape[0]} != n_passages {n_passages}"
        return cls(
            phrases=phrases,
            n_passages=n_passages,
            facts=facts,
            fact_to_phrase=[tuple(t) for t in meta["fact_to_phrase"]],
            ent_to_chunks={int(k): v for k, v in meta["ent_to_chunks"].items()},
            rel_edges=_edges(meta["rel_edges"]),
            ctx_edges=[tuple(e) for e in meta["ctx_edges"]],
            syn_edges=_edges(meta["syn_edges"]),
            phrase_emb=phrase_emb,
            passage_emb=passage_emb,
            fact_emb=fact_emb,
            embedder_model=meta.get("embedder_model"),   # None for legacy caches
        )

    @staticmethod
    def is_cached(path: str) -> bool:
        return os.path.exists(os.path.join(path, "meta.json"))


def build_igraph(index: Hippo2Index):
    """Undirected weighted graph over phrase nodes [0,n_ph) + passage nodes [n_ph, n_ph+n_pass)."""
    import igraph as ig
    n_ph = index.n_phrases
    n = n_ph + index.n_passages
    w: dict[tuple, float] = {}
    # Relation edges: the original stores BOTH (a,b) and (b,a) in node_to_node_stats and
    # add_new_edges adds every entry, so an undirected pair gets TWO parallel edges (each = count)
    # -> effective PPR weight 2*count. We replicate that with a single edge of weight 2*count.
    for k, v in index.rel_edges.items():           # phrase-phrase relation
        w[k] = w.get(k, 0.0) + 2.0 * v
    for k, v in index.syn_edges.items():           # phrase-phrase synonym (single direction, weight=cos)
        w[k] = w.get(k, 0.0) + v
    for (pid, eid) in index.ctx_edges:             # passage-phrase context (single direction, weight 1.0)
        a, b = eid, n_ph + pid                      # phrase node id, passage node id
        key = (a, b) if a < b else (b, a)
        w[key] = w.get(key, 0.0) + 1.0
    edges = list(w.keys())
    weights = list(w.values())
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weights if weights else []
    return g
