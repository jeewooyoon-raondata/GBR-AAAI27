"""HippoRAG v1 online retrieval (paper §2.3, reference legacy code).

Per query (needs ONE LLM call for query NER, unlike PropRAG):
  1. query NER -> named entities (normalized)
  2. link each entity to its top-1 phrase node by e5 cosine
  3. seed reset vector with node-specificity weights of linked phrases
  4. single Personalized PageRank on the phrase graph (igraph, damping 0.5)
  5. passage score = doc_phrase @ ppr_phrase_probs  -> min-max -> rank
  6. (optional) blend with dense DPR if linking confidence is low (default off)
"""
from __future__ import annotations

import os
import sys

import numpy as np

from src.common.data import Passage
from src.common.ppr import ppr_igraph
from src.common.registry import register
from src.retrievers.base import BaseRetriever
from src.retrievers.hipporag import prompts
from src.retrievers.hipporag.graph import HippoIndex, build_igraph, processing_phrases


def _min_max(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else (x / hi if hi > 0 else np.zeros_like(x))


@register("hipporag")
class HippoRAGRetriever(BaseRetriever):
    def __init__(self, config: dict, embedder, llm=None):
        self.cfg = config
        self.p = config["hipporag"]
        self.embedder = embedder
        self.llm = llm                      # required online (query NER)
        self.cache_path = os.path.join(config["cache_dir"], config.get("cache_name", config["dataset"]))
        self.idx: HippoIndex | None = None
        self.g = None
        self.spec = None

    def index(self, corpus: list[Passage]) -> None:
        if not HippoIndex.is_cached(self.cache_path):
            raise FileNotFoundError(f"No HippoRAG index at {self.cache_path}. Run run_index.py first.")
        self.idx = HippoIndex.load(self.cache_path)
        # encoder-identity guard: a cache built with a different embedder is invalid
        if self.idx.embedder_model is not None:
            assert self.idx.embedder_model == self.embedder.model_name, (
                f"HippoRAG cache embedder mismatch: cache built with "
                f"{self.idx.embedder_model!r} but current embedder is "
                f"{self.embedder.model_name!r}. Re-index or use the matching embedder."
            )
        else:
            print(f"[hipporag] WARNING: legacy cache at {self.cache_path} has no "
                  f"embedder_model stamp; assuming it matches {self.embedder.model_name!r}",
                  file=sys.stderr)
        assert self.idx.n_passages == len(corpus), (
            f"HippoRAG cache passage count {self.idx.n_passages} != corpus size "
            f"{len(corpus)}; cache is stale, re-index."
        )
        self.g = build_igraph(self.idx)
        self.spec = self.idx.node_specificity()

    def _query_ner(self, question: str) -> list[str]:
        from src.retrievers.hipporag.indexer import _entities_from
        if self.llm is None:
            print("[hipporag] WARNING: self.llm is None; query NER skipped, "
                  "HippoRAG degrades to pure DPR fallback", file=sys.stderr)
            return []
        try:
            ents = _entities_from(self.llm.chat_json(prompts.query_ner_messages(question), max_tokens=256))
            return list(dict.fromkeys(p for p in (processing_phrases(e) for e in ents) if p))
        except Exception as e:  # noqa: BLE001
            print(f"[hipporag] WARNING: query NER failed ({e!r}); falling back to "
                  "pure DPR for this query", file=sys.stderr)
            return []

    def retrieve(self, question: str, top_k: int = 10) -> list[int]:
        idx = self.idx
        q_emb = self.embedder.encode_queries([question])[0]          # for DPR / fallback

        ents = self._query_ner(question)
        link_scores = []
        reset = np.zeros(idx.n_phrases)
        if ents and idx.n_phrases > 0:
            ent_emb = self.embedder.encode_passages(ents)            # symmetric phrase encoding
            sims = ent_emb @ idx.phrase_emb.T                        # (n_ents, n_phrases)
            for row in sims:
                pid = int(np.argmax(row))
                link_scores.append(float(row[pid]))
                w = self.spec[pid] if self.p.get("node_specificity", True) else 1.0
                reset[pid] = max(reset[pid], w)

        # DPR passage scores (for fallback / ensemble)
        dpr = _min_max(idx.passage_emb @ q_emb)

        if reset.sum() <= 0:                                         # no entities linked -> dense fallback
            return np.argsort(dpr)[::-1][:top_k].tolist()

        ppr = ppr_igraph(self.g, reset, self.p["damping"])           # (n_phrases,)
        ppr_doc = _min_max(np.asarray(idx.doc_phrase @ ppr).ravel())  # (n_passages,)

        doc_prob = ppr_doc
        if self.p.get("doc_ensemble", False) and link_scores:
            if min(link_scores) < self.p.get("recognition_threshold", 0.9):
                doc_prob = 0.5 * ppr_doc + 0.5 * dpr

        return np.argsort(doc_prob)[::-1][:top_k].tolist()
