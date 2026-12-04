"""Pure dense passage retrieval (no graph/PPR) — embedder-only baseline.
score(q, passage) = cos(encode_query(q), encode_passage(passage)); rank top-k.
Reuses cached passage embeddings (passage_emb.npy) when present for apples-to-apples
with the graph methods; otherwise encodes the corpus.
"""
from __future__ import annotations
import os
import json
import sys
import numpy as np
from src.common.data import Passage
from src.common.registry import register
from src.retrievers.base import BaseRetriever


@register("dense")
class DenseRetriever(BaseRetriever):
    def __init__(self, config: dict, embedder, llm=None):
        self.cfg = config
        self.embedder = embedder
        self.llm = llm
        self.cache_path = os.path.join(config["cache_dir"], config.get("cache_name", config["dataset"]))
        self.passage_emb = None

    def index(self, corpus: list[Passage]) -> None:
        cached = os.path.join(self.cache_path, "passage_emb.npy")
        meta = os.path.join(self.cache_path, "passage_emb.meta.json")
        if os.path.exists(cached):
            self.passage_emb = np.load(cached)
            assert self.passage_emb.shape[0] == len(corpus), "cached passage_emb size mismatch"
            assert self.passage_emb.shape[1] == self.embedder.dim, \
                f"cached passage_emb dim {self.passage_emb.shape[1]} != embedder.dim {self.embedder.dim}"
            self._check_model_meta(meta)
        else:
            self.passage_emb = self.embedder.encode_passages([p.as_text() for p in corpus], show=True)
            self._write_model_meta(meta, len(corpus))

    def _write_model_meta(self, meta_path: str, n: int) -> None:
        try:
            os.makedirs(os.path.dirname(meta_path), exist_ok=True)
            with open(meta_path, "w") as f:
                json.dump({"model": self.embedder.model_name, "dim": int(self.embedder.dim), "n": int(n)}, f)
        except Exception as e:  # cache stamp is best-effort, never fatal
            print(f"[dense] WARN: could not write cache meta {meta_path}: {e}", file=sys.stderr)

    def _check_model_meta(self, meta_path: str) -> None:
        # Guard against the e5/bge cache-path collision: a cache built with a different
        # embedder must fail loudly rather than silently produce cross-model cosines.
        if not os.path.exists(meta_path):
            print(f"[dense] WARN: cache {meta_path} has no model stamp (legacy cache); "
                  f"cannot verify it was built with {self.embedder.model_name}", file=sys.stderr)
            return
        m = json.load(open(meta_path)).get("model")
        assert m == self.embedder.model_name, \
            f"cached passage_emb built with {m!r} but embedder is {self.embedder.model_name!r}"

    def retrieve(self, question: str, top_k: int = 10) -> list[int]:
        q = self.embedder.encode_queries([question])[0]
        scores = self.passage_emb @ q
        return np.argsort(scores)[::-1][:top_k].tolist()
