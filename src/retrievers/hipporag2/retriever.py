"""HippoRAG2 online retrieval (OSU-NLP-Group/HippoRAG @main, retrieve() path).

Per query (TWO embeddings + ONE LLM call for triple filtering):
  1. embed query twice: query->fact and query->passage instructions
  2. fact_scores = min_max(fact_emb . q_fact)        # query->fact retrieval
  3. take top `link_top_k` facts; recognition memory = LLM filters them to relevant ones
  4. fallback: if no fact survives -> pure dense passage retrieval
  5. seeds: phrase nodes from surviving facts (weight = avg of fact_score / #chunks-with-phrase,
            keep top link_top_k phrases) + ALL passage nodes (weight = min_max(DPR) * 0.05)
  6. PPR over phrase+passage graph (igraph prpack, damping 0.5); rank by passage-node PPR score
"""
from __future__ import annotations

import difflib
import os
import sys

import numpy as np

from src.common.data import Passage
from src.common.ppr import ppr_igraph
from src.common.registry import register
from src.retrievers.base import BaseRetriever
from src.retrievers.hipporag2 import prompts
from src.retrievers.hipporag2.graph import Hippo2Index, build_igraph

# query instructions, verbatim from HippoRAG2 get_query_embeddings()
FACT_TASK = "Given a question, retrieve relevant triplet facts that matches this question."
PASSAGE_TASK = "Given a question, retrieve relevant documents that best answer the question."


def _min_max(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.ones_like(x)   # original: all-ones if flat


@register("hipporag2")
class HippoRAG2Retriever(BaseRetriever):
    def __init__(self, config: dict, embedder, llm=None):
        self.cfg = config
        self.p = config["hipporag2"]
        self.embedder = embedder
        self.llm = llm                                  # required online (triple filter)
        self.cache_path = os.path.join(config["cache_dir"], config.get("cache_name", config["dataset"]))
        self.link_top_k = int(self.p.get("link_top_k", 5))
        self.passage_node_weight = float(self.p.get("passage_node_weight", 0.05))
        self.damping = float(self.p.get("damping", 0.5))
        self.idx: Hippo2Index | None = None
        self.g = None

    def index(self, corpus: list[Passage]) -> None:
        if not Hippo2Index.is_cached(self.cache_path):
            raise FileNotFoundError(f"No HippoRAG2 index at {self.cache_path}. Run run_index.py first.")
        self.idx = Hippo2Index.load(self.cache_path)
        # encoder identity guard: a cache embedded with a different model is silently wrong
        if self.idx.embedder_model is not None:
            assert self.idx.embedder_model == self.embedder.model_name, (
                f"Cache embedder mismatch: index built with '{self.idx.embedder_model}' "
                f"but retriever uses '{self.embedder.model_name}'"
            )
        else:
            print(f"[hipporag2] WARNING: legacy cache at {self.cache_path} has no embedder_model "
                  f"stamp; cannot verify encoder identity (assuming '{self.embedder.model_name}')",
                  file=sys.stderr)
        # the loaded index must describe exactly this corpus
        assert self.idx.n_passages == len(corpus), (
            f"Cache passage count {self.idx.n_passages} != corpus size {len(corpus)}"
        )
        self.g = build_igraph(self.idx)

    # ---- recognition memory: LLM filters the top facts ----
    def _filter_facts(self, question: str, cand_idx: list[int]) -> list[int]:
        cand = [self.idx.facts[i] for i in cand_idx]
        if self.llm is None:                             # no LLM wired -> recognition memory disabled
            print("[hipporag2] WARNING: _filter_facts called with self.llm is None; "
                  "skipping recognition-memory filter and keeping all candidate facts",
                  file=sys.stderr)
            return cand_idx
        try:
            out = self.llm.chat_json(prompts.filter_messages(question, cand), max_tokens=512)
        except Exception as e:
            # filter failure -> keep candidates (unchanged behavior), but make it visible:
            # a systematically broken/missing LLM would otherwise silently degrade to no filtering
            print(f"[hipporag2] WARNING: fact filter LLM call failed ({type(e).__name__}: {e}); "
                  "keeping all candidate facts", file=sys.stderr)
            return cand_idx                              # filter failure -> keep candidates
        kept = out.get("fact") if isinstance(out, dict) else (out if isinstance(out, list) else None)
        if not isinstance(kept, list):
            return cand_idx
        cand_strs = [str([str(x).lower() for x in f]) for f in cand]
        survivors: list[int] = []
        for f in kept:
            if not isinstance(f, (list, tuple)):
                continue
            key = str([str(x).lower() for x in f])
            # NOTE/FOOTGUN: cutoff=0.0 means get_close_matches always returns a match
            # (every candidate is "close enough"), so a hallucinated fact maps to the
            # nearest candidate rather than being dropped. Left as-is to preserve
            # reproducibility of existing runs; revisit if tightening recognition memory.
            m = difflib.get_close_matches(key, cand_strs, n=1, cutoff=0.0)
            if m:
                survivors.append(cand_idx[cand_strs.index(m[0])])
        # dedupe, preserve order
        seen, uniq = set(), []
        for i in survivors:
            if i not in seen:
                seen.add(i); uniq.append(i)
        return uniq

    def retrieve(self, question: str, top_k: int = 10) -> list[int]:
        idx = self.idx
        n_ph = idx.n_phrases
        q_fact = self.embedder.encode_queries([question], task=FACT_TASK)[0]
        q_pass = self.embedder.encode_queries([question], task=PASSAGE_TASK)[0]

        # query -> passage DPR (used for seeds and fallback)
        dpr = _min_max(idx.passage_emb @ q_pass)

        # query -> fact, take top-k, filter via recognition memory
        surviving: list[int] = []
        fact_scores = None
        if idx.fact_emb.shape[0] > 0:
            fact_scores = _min_max(idx.fact_emb @ q_fact)
            top = np.argsort(fact_scores)[::-1][:self.link_top_k].tolist()
            surviving = self._filter_facts(question, top)

        if not surviving:                                # fallback: pure dense passage retrieval
            return np.argsort(dpr)[::-1][:top_k].tolist()

        # ---- phrase seed weights from surviving facts ----
        phrase_w = np.zeros(n_ph)
        occurs = np.zeros(n_ph)
        for fi in surviving:
            fs = float(fact_scores[fi])
            for ph in idx.fact_to_phrase[fi]:
                if ph is None:
                    continue
                w = fs
                nch = len(idx.ent_to_chunks.get(ph, []))
                if nch > 0:
                    w /= nch
                phrase_w[ph] += w
                occurs[ph] += 1
        m = occurs > 0
        phrase_w[m] /= occurs[m]
        # keep only the top link_top_k phrase seeds (get_top_k_weights)
        nz = np.nonzero(phrase_w)[0]
        if nz.size > self.link_top_k:
            drop = nz[np.argsort(phrase_w[nz])[::-1][self.link_top_k:]]
            phrase_w[drop] = 0.0

        # ---- passage seed weights = min_max(DPR) * passage_node_weight, for ALL passages ----
        node_weights = np.zeros(n_ph + idx.n_passages)
        node_weights[:n_ph] = phrase_w
        node_weights[n_ph:] = dpr * self.passage_node_weight

        if node_weights.sum() <= 0:
            return np.argsort(dpr)[::-1][:top_k].tolist()

        ppr = ppr_igraph(self.g, node_weights, self.damping)
        doc_scores = ppr[n_ph:]                          # passage-node PageRank
        return np.argsort(doc_scores)[::-1][:top_k].tolist()
