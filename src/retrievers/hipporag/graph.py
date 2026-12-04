"""HippoRAG v1 knowledge-graph container + assembly.

Graph nodes are PHRASE (entity) nodes only — passages are NOT graph vertices; the
phrase<->passage relationship is held in a sparse count matrix ``doc_phrase`` and
used to project PPR phrase scores onto passages (paper's |N|x|P| matrix P).

Edges (undirected, weighted):
  - relation edges : subject<->object of every extracted triple, weight = co-occur count
  - synonymy edges : phrase pairs with cos(emb) >= tau, weight = similarity
Node specificity s_i = 1 / (#passages containing phrase i)  (IDF-like; paper §"Node Specificity").
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


def processing_phrases(phrase: str) -> str:
    # reference HippoRAG normalization: lowercase, keep alphanumerics + spaces
    return re.sub(r"[^A-Za-z0-9 ]", " ", (phrase or "").lower()).strip()


@dataclass
class HippoIndex:
    phrases: list[str]                  # normalized phrase strings; idx == node id
    n_passages: int
    doc_phrase: sp.csr_matrix           # (n_passages, n_phrases) integer counts
    phrase_emb: np.ndarray              # (n_phrases, d)
    passage_emb: np.ndarray             # (n_passages, d)  (for optional DPR ensemble)
    rel_edges: dict[tuple, float]       # (a,b) a<b -> triple co-occurrence weight
    syn_edges: dict[tuple, float]       # (a,b) a<b -> synonymy weight (cosine sim)
    embedder_model: str | None = None   # encoder identity stamp; None for legacy caches

    @property
    def n_phrases(self) -> int:
        return len(self.phrases)

    def node_specificity(self) -> np.ndarray:
        doc_count = np.asarray((self.doc_phrase > 0).sum(axis=0)).ravel()  # (n_phrases,)
        s = np.ones(self.n_phrases, dtype=float)
        nz = doc_count > 0
        s[nz] = 1.0 / doc_count[nz]
        return s

    # ---- persistence ----
    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        sp.save_npz(os.path.join(path, "doc_phrase.npz"), self.doc_phrase)
        np.save(os.path.join(path, "phrase_emb.npy"), self.phrase_emb)
        np.save(os.path.join(path, "passage_emb.npy"), self.passage_emb)
        meta = {
            "phrases": self.phrases,
            "n_passages": self.n_passages,
            "rel_edges": {f"{a},{b}": w for (a, b), w in self.rel_edges.items()},
            "syn_edges": {f"{a},{b}": w for (a, b), w in self.syn_edges.items()},
            "embedder_model": self.embedder_model,
        }
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "HippoIndex":
        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)
        def _edges(d):
            return {tuple(int(x) for x in k.split(",")): float(w) for k, w in d.items()}
        obj = cls(
            phrases=meta["phrases"],
            n_passages=meta["n_passages"],
            doc_phrase=sp.load_npz(os.path.join(path, "doc_phrase.npz")).tocsr(),
            phrase_emb=np.load(os.path.join(path, "phrase_emb.npy")),
            passage_emb=np.load(os.path.join(path, "passage_emb.npy")),
            rel_edges=_edges(meta["rel_edges"]),
            syn_edges=_edges(meta["syn_edges"]),
            embedder_model=meta.get("embedder_model"),
        )
        # shape sanity asserts (must hold for any consistent cache)
        assert obj.phrase_emb.shape[0] == obj.n_phrases, \
            f"phrase_emb rows {obj.phrase_emb.shape[0]} != n_phrases {obj.n_phrases}"
        assert obj.passage_emb.shape[0] == obj.n_passages, \
            f"passage_emb rows {obj.passage_emb.shape[0]} != n_passages {obj.n_passages}"
        assert obj.doc_phrase.shape == (obj.n_passages, obj.n_phrases), \
            f"doc_phrase shape {obj.doc_phrase.shape} != ({obj.n_passages}, {obj.n_phrases})"
        return obj

    @staticmethod
    def is_cached(path: str) -> bool:
        return os.path.exists(os.path.join(path, "meta.json"))


def build_igraph(index: HippoIndex):
    """Undirected weighted phrase graph: relation + synonymy edges combined."""
    import igraph as ig
    w: dict[tuple, float] = {}
    for k, v in index.rel_edges.items():
        w[k] = w.get(k, 0.0) + v
    for k, v in index.syn_edges.items():
        w[k] = w.get(k, 0.0) + v
    edges = list(w.keys())
    weights = list(w.values())
    g = ig.Graph(n=index.n_phrases, edges=edges, directed=False)
    if weights:
        g.es["weight"] = weights
    else:
        g.es["weight"] = []
    # (no 'gid' vertex attr: HippoRAG v1 runs PPR over the full phrase graph, never an induced subgraph)
    return g


def build_synonymy(phrases: list[str], phrase_emb: np.ndarray, tau: float,
                   max_nn: int = 100) -> dict[tuple, float]:
    """Chunked cosine-similarity synonymy edges (a<b -> sim), e5-calibrated tau,
    >2 alnum-char filter, <=max_nn neighbours/node (reference HippoRAG rules)."""
    n = len(phrases)
    syn: dict[tuple, float] = {}
    if n <= 1:
        return syn
    CHUNK = 2048
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        block = phrase_emb[start:stop] @ phrase_emb.T
        for r in range(stop - start):
            a = start + r
            if len(re.sub(r"[^A-Za-z0-9]", "", phrases[a])) <= 2:
                continue
            row = block[r]
            row[a] = 0.0
            cand = np.where(row >= tau)[0]
            cand = np.array([b for b in cand if phrases[b] != ""], dtype=int)
            if cand.size == 0:
                continue
            if cand.size > max_nn:
                cand = cand[np.argsort(row[cand])[::-1][:max_nn]]
            for b in cand.tolist():
                key = (a, b) if a < b else (b, a)
                if a != b:
                    syn[key] = max(syn.get(key, 0.0), float(row[b]))
    return syn
