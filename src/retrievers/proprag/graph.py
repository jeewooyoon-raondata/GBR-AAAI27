"""Proposition graph container + assembly (PropRAG Appendix A.1).

Graph nodes  V = V_entity ∪ V_passage   (propositions are NOT nodes; they are
implicit hyper-edges represented as entity cliques, and are kept as separate
objects with their own embeddings for the beam search).

Node index layout (single square adjacency of size n_ent + n_pass):
    entity nodes : [0, n_ent)
    passage nodes: [n_ent, n_ent + n_pass)

Edges (undirected, weighted by co-occurrence count):
    - entity clique     : all entity pairs co-occurring in one proposition
    - passage containment: entity <-> its source passage
    - synonymy          : entity pairs with cos(emb) >= tau_syn
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


def normalize_entity(e: str) -> str:
    # Reference identity is the RAW surface string (compute_mdhash_id returns prefix+content,
    # case-sensitive, no normalization). Case/space variants merge only via synonymy edges.
    return e or ""


@dataclass
class Proposition:
    text: str
    ent_ids: list[int]   # entity node indices
    pid: int             # source passage id


@dataclass
class PropIndex:
    entities: list[str]                 # canonical (display) entity strings, idx == entity node id
    propositions: list[Proposition]
    n_passages: int
    adj: sp.csr_matrix                  # (n_ent+n_pass)^2 weighted undirected
    entity_emb: np.ndarray              # (n_ent, d)
    prop_emb: np.ndarray                # (n_prop, d)
    passage_emb: np.ndarray             # (n_pass, d)
    synonyms: dict[int, set[int]]       # entity id -> synonym entity ids
    ent_passages: dict[int, set[int]]   # entity id -> source passage ids
    embedder_model: str | None = None   # encoder identity stamp (None for legacy caches)

    @property
    def n_entities(self) -> int:
        return len(self.entities)

    def pnode(self, pid: int) -> int:
        """passage id -> graph node index."""
        return self.n_entities + pid

    def node_to_pid(self, node: int) -> int:
        return node - self.n_entities

    # ---- persistence ----
    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        sp.save_npz(os.path.join(path, "adj.npz"), self.adj)
        np.save(os.path.join(path, "entity_emb.npy"), self.entity_emb)
        np.save(os.path.join(path, "prop_emb.npy"), self.prop_emb)
        np.save(os.path.join(path, "passage_emb.npy"), self.passage_emb)
        meta = {
            "entities": self.entities,
            "n_passages": self.n_passages,
            "propositions": [{"text": p.text, "ent_ids": p.ent_ids, "pid": p.pid}
                             for p in self.propositions],
            "synonyms": {str(k): sorted(v) for k, v in self.synonyms.items()},
            "ent_passages": {str(k): sorted(v) for k, v in self.ent_passages.items()},
            "embedder_model": self.embedder_model,
        }
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "PropIndex":
        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)
        props = [Proposition(p["text"], p["ent_ids"], p["pid"]) for p in meta["propositions"]]
        idx = cls(
            entities=meta["entities"],
            propositions=props,
            n_passages=meta["n_passages"],
            adj=sp.load_npz(os.path.join(path, "adj.npz")).tocsr(),
            entity_emb=np.load(os.path.join(path, "entity_emb.npy")),
            prop_emb=np.load(os.path.join(path, "prop_emb.npy")),
            passage_emb=np.load(os.path.join(path, "passage_emb.npy")),
            synonyms={int(k): set(v) for k, v in meta["synonyms"].items()},
            ent_passages={int(k): set(v) for k, v in meta["ent_passages"].items()},
            embedder_model=meta.get("embedder_model"),
        )
        # load-time shape invariants guaranteed by save()
        assert idx.passage_emb.shape[0] == idx.n_passages, (
            f"passage_emb rows {idx.passage_emb.shape[0]} != n_passages {idx.n_passages}")
        assert idx.prop_emb.shape[0] == len(idx.propositions), (
            f"prop_emb rows {idx.prop_emb.shape[0]} != n_propositions {len(idx.propositions)}")
        assert idx.entity_emb.shape[0] == idx.n_entities, (
            f"entity_emb rows {idx.entity_emb.shape[0]} != n_entities {idx.n_entities}")
        return idx

    @staticmethod
    def is_cached(path: str) -> bool:
        return os.path.exists(os.path.join(path, "meta.json"))


def build_igraph(index: "PropIndex"):
    """Build the undirected weighted igraph exactly as the reference does.

    Vertices: entities [0, n_ent) then passages [n_ent, n_ent+n_pass). Proposition
    nodes are NOT vertices (they live in the beam search). Edge weights replicate the
    reference's node_to_node_stats with both-direction inserts merged into single
    undirected edges:
      - entity clique : +2 per shared proposition (both directions in the original)
      - synonymy      : +2*sim (both directions)
      - passage->entity containment : 1.0 (single direction)
    `gid` vertex attribute carries the original global id so induced subgraphs can be
    mapped back.
    """
    import igraph as ig

    n_ent = index.n_entities
    n = n_ent + index.n_passages
    ent_w: dict[tuple, float] = {}
    contain: set[tuple] = set()
    for p in index.propositions:
        ids = sorted(set(p.ent_ids))
        pnode = n_ent + p.pid
        for e in ids:
            contain.add((e, pnode))
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                k = (ids[i], ids[j])
                ent_w[k] = ent_w.get(k, 0.0) + 2.0
    for a, partners in index.synonyms.items():
        for b in partners:
            if a < b:
                sim = float(index.entity_emb[a] @ index.entity_emb[b])
                ent_w[(a, b)] = ent_w.get((a, b), 0.0) + 2.0 * sim

    edges = list(ent_w.keys()) + list(contain)
    weights = list(ent_w.values()) + [1.0] * len(contain)
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weights
    g.vs["gid"] = list(range(n))
    return g


def ppr_igraph(g, reset, damping: float):
    """Personalized PageRank via igraph prpack (matches the reference call)."""
    import numpy as _np
    r = _np.array(reset, dtype=float)              # copy: never mutate the caller's reset array
    r[_np.isnan(r) | (r < 0)] = 0.0                # sanitize NaN/negatives (parity with common/ppr.py)
    if r.sum() <= 0:
        return _np.zeros(g.vcount())
    scores = g.personalized_pagerank(damping=damping, directed=False,
                                     weights="weight", reset=r.tolist(),
                                     implementation="prpack")
    return _np.asarray(scores)


def build_graph(entities: list[str], propositions: list[Proposition], n_passages: int,
                entity_emb: np.ndarray, tau_syn: float) -> tuple[sp.csr_matrix, dict, dict]:
    """Assemble the weighted undirected adjacency + synonym/containment maps."""
    n_ent = len(entities)
    n = n_ent + n_passages
    rows, cols, vals = [], [], []

    def add(a: int, b: int, w: float = 1.0):
        rows.append(a); cols.append(b); vals.append(w)
        rows.append(b); cols.append(a); vals.append(w)

    ent_passages: dict[int, set[int]] = {}
    for p in propositions:
        ids = sorted(set(p.ent_ids))
        # entity clique (implicit proposition hyper-edge)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                add(ids[i], ids[j], 1.0)
        # passage containment
        pnode = n_ent + p.pid
        for e in ids:
            add(e, pnode, 1.0)
            ent_passages.setdefault(e, set()).add(p.pid)

    # synonymy edges via embedding similarity (cosine; emb already L2-normalised).
    # Reference: weight = similarity score, at most 100 neighbours per node, sim >= tau.
    # Chunked to keep memory bounded for large entity sets (tens of thousands).
    synonyms: dict[int, set[int]] = {}
    MAX_NN = 100
    if n_ent > 1:
        CHUNK = 2048
        for start in range(0, n_ent, CHUNK):
            stop = min(start + CHUNK, n_ent)
            block = entity_emb[start:stop] @ entity_emb.T          # (c, n_ent)
            for r in range(stop - start):
                a = start + r
                # reference: only entities with >2 alphanumeric chars get synonym edges
                if len(re.sub(r"[^A-Za-z0-9]", "", entities[a])) <= 2:
                    continue
                row = block[r]
                row[a] = 0.0                                       # drop self
                cand = np.where(row >= tau_syn)[0]
                cand = np.array([b for b in cand if entities[b] != ""], dtype=int)
                if cand.size == 0:
                    continue
                if cand.size > MAX_NN:                             # keep top-100 by sim
                    cand = cand[np.argsort(row[cand])[::-1][:MAX_NN]]
                for b in cand.tolist():
                    w = float(row[b])
                    add(a, b, w)                                  # symmetric; accumulates via sum_duplicates
                    synonyms.setdefault(a, set()).add(int(b))
                    synonyms.setdefault(int(b), set()).add(a)

    adj = sp.csr_matrix((vals, (rows, cols)), shape=(n, n)) if rows else sp.csr_matrix((n, n))
    adj.sum_duplicates()
    return adj, synonyms, ent_passages
