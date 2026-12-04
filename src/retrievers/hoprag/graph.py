"""HopRAG graph container (LIU-Hao-2002/HopRAG, Neo4j -> numpy/dict here).

Nodes = passage chunks (pid == corpus index). Directed edges source->target are created when
an OUT-coming ("pending") question of `source` best-matches an IN-coming ("answerable") question
of `target` (hybrid dense+sparse similarity). At query time we BFS over these edges.

We store the minimum needed online: passage embeddings (initial dense seed) + the directed
adjacency (out-neighbours per node). Per-edge out-question text is kept for optional
edge-level reasoning, but the default BFS judges nodes by passage text.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class HopIndex:
    n_passages: int
    passage_emb: np.ndarray                 # (n_passages, d)
    adj: dict[int, list[int]]               # pid -> list of out-neighbour pids (directed)
    embedder_model: str | None = None       # encoder identity stamp (None for legacy caches)

    @staticmethod
    def is_cached(path: str) -> bool:
        return os.path.exists(os.path.join(path, "meta.json")) and \
               os.path.exists(os.path.join(path, "passage_emb.npy"))

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        np.save(os.path.join(path, "passage_emb.npy"), self.passage_emb)
        meta = {"n_passages": self.n_passages,
                "embedder_model": self.embedder_model,   # encoder-identity stamp (patch 1)
                "adj": {str(k): v for k, v in self.adj.items()}}
        json.dump(meta, open(os.path.join(path, "meta.json"), "w"))

    @staticmethod
    def load(path: str) -> "HopIndex":
        meta = json.load(open(os.path.join(path, "meta.json")))
        adj = {int(k): v for k, v in meta["adj"].items()}
        passage_emb = np.load(os.path.join(path, "passage_emb.npy"))
        n_passages = meta["n_passages"]
        # load-time shape invariant (patch 2): save() guarantees one row per passage
        assert passage_emb.shape[0] == n_passages, \
            f"HopIndex corrupt: passage_emb rows {passage_emb.shape[0]} != n_passages {n_passages}"
        return HopIndex(
            n_passages=n_passages,
            passage_emb=passage_emb,
            adj=adj,
            embedder_model=meta.get("embedder_model"),   # absent -> None (legacy cache)
        )
