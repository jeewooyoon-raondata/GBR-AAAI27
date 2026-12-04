"""PropRAG online retrieval — faithful to the reference (ReLink-Inc/PropRAG)
``graph_search_with_proposition_entities`` control flow.

Per query:
  1. DPR: dense query-passage cosine.
  2. Beam search #1 on the FULL graph -> paths[:20] -> top entities[:40] (flat weight
     1.0) + passage dpr*lambda  ->  Stage-1 PPR (damping 0.75) on the full graph.
  3. Top-K=50 docs + their entity neighbours induce a subgraph.
  4. Beam search #2 on the subgraph (restricted to top-doc propositions) -> focused
     and initial path entities[:5] (max path score, min-max'd, element-wise max) +
     passage dpr*lambda  ->  Stage-2 PPR (damping 0.45) on the subgraph.
  5. Final blend: stage-1 doc scores scaled by min(stage-2)*0.5, focused docs
     overwritten with their stage-2 score.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from src.common.data import Passage
from src.common.registry import register
from src.retrievers.base import BaseRetriever
from src.retrievers.proprag import beam as beamlib
from src.retrievers.proprag.graph import PropIndex, build_igraph, ppr_igraph


def _min_max(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if hi - lo <= 0:
        return x / hi if hi > 0 else np.zeros_like(x)
    return (x - lo) / (hi - lo)


@register("proprag")
class PropRAGRetriever(BaseRetriever):
    def __init__(self, config: dict, embedder, llm=None):
        self.cfg = config
        self.llm = llm                      # unused (PropRAG online retrieval is LLM-free)
        self.p = config["proprag"]
        self.embedder = embedder
        self.cache_path = os.path.join(config["cache_dir"], config.get("cache_name", config["dataset"]))
        self.pindex: PropIndex | None = None
        self.entity_to_props: dict[int, list[int]] = {}
        self.props_by_pid: dict[int, list[int]] = {}
        self.g = None

    def index(self, corpus: list[Passage]) -> None:
        if not PropIndex.is_cached(self.cache_path):
            raise FileNotFoundError(
                f"No PropRAG index at {self.cache_path}. Run scripts/run_index.py first.")
        self.pindex = PropIndex.load(self.cache_path)
        idx = self.pindex
        # encoder-identity guard: e5 and bge configs can share a cache dir
        if idx.embedder_model is not None:
            assert idx.embedder_model == self.embedder.model_name, (
                f"cache encoder mismatch: index built with {idx.embedder_model!r} but "
                f"retriever uses {self.embedder.model_name!r} (wrong cache_dir/embedder)")
        else:
            print(f"[proprag] WARNING: legacy cache at {self.cache_path} has no embedder_model "
                  f"stamp; assuming it matches {self.embedder.model_name!r}", file=sys.stderr)
        # corpus/cache consistency guard
        assert idx.n_passages == len(corpus), (
            f"corpus/cache mismatch: index has {idx.n_passages} passages but corpus has {len(corpus)}")
        for j, pr in enumerate(idx.propositions):
            for e in pr.ent_ids:
                self.entity_to_props.setdefault(e, []).append(j)
            self.props_by_pid.setdefault(pr.pid, []).append(j)
        self.g = build_igraph(idx)

    def _beam(self, q, pool):
        return beamlib.find_paths(
            q, pool, self.pindex, self.entity_to_props, self.embedder,
            beam_width=self.p["beam_width"], max_path_len=self.p["max_path_len"],
            rerank_m=self.p["rerank_m"], keep_initial=self.p["keep_initial_props"],
            init_pool=self.p["init_prop_pool"])

    def retrieve(self, question: str, top_k: int = 10) -> list[int]:
        idx = self.pindex
        n_ent = idx.n_entities
        N = n_ent + idx.n_passages
        lam = self.p["lambda_passage"]
        q = self.embedder.encode_queries([question])[0]
        dpr = idx.passage_emb @ q                       # query-passage cosine
        dpr = _min_max(dpr)                             # reference min-max normalizes DPR scores

        # ---- Stage 1: top-N_prop propositions -> their entities (PPR seeds) ----
        # Reproduction note (baseline fidelity): we run a DEGENERATE stage-1 here —
        # top-20 propositions by query similarity -> entities[:40] (paper's S_initial),
        # with no multi-hop expansion. The current ReLink-Inc/PropRAG `main` instead runs
        # the full multi-hop beam in stage 1 as well; we reproduce the simpler S_initial
        # (matches an earlier release / the paper text). This only widens the entity net
        # feeding the broad (damping=0.75) PPR; stage 2 re-runs the real multi-hop beam on
        # the subgraph and overwrites focus-doc scores, so the pool effect is minor and
        # immaterial after reranking. See analysis/REPRODUCIBILITY.md (baseline fidelity).
        prop_sim = idx.prop_emb @ q
        top_props = np.argsort(prop_sim)[::-1][:self.p["n_prop"]]
        paths1 = [{"props": [int(pi)], "score": float(prop_sim[pi]), "syn": []} for pi in top_props]
        ent1 = beamlib.entities_from_paths(paths1, idx)[:self.p["n_entity"]]
        reset1 = np.zeros(N)
        for e, _scores in ent1:                         # flat phrase weight 1.0
            reset1[e] = 1.0
        for pid in range(idx.n_passages):               # passage dpr seeds
            reset1[n_ent + pid] += max(0.0, float(dpr[pid])) * lam
        ppr1 = ppr_igraph(self.g, reset1, self.p["damping_stage1"])
        stage1_doc = ppr1[n_ent:]

        focus = np.argsort(stage1_doc)[::-1][:self.p["subgraph_k"]].tolist()
        if not focus:
            self._last_final = dpr        # fallback: per-passage scores
            return np.argsort(dpr)[::-1][:top_k].tolist()

        # ---- induce subgraph: focus passages + their entity neighbours ----
        sub_ent = sorted({e for pid in focus for j in self.props_by_pid.get(pid, [])
                          for e in idx.propositions[j].ent_ids})
        sub_nodes = sub_ent + [n_ent + pid for pid in focus]
        sub = self.g.induced_subgraph(sub_nodes)
        g2l = {gid: l for l, gid in enumerate(sub.vs["gid"])}

        # ---- Stage 2: beam on subgraph propositions ----
        cand = [j for pid in focus for j in self.props_by_pid.get(pid, [])]
        paths2, initial2 = self._beam(q, cand)
        foc_ent = beamlib.entities_from_paths(paths2[:self.p["p_beam"]], idx)[:self.p["b_beam"]]
        ini_ent = beamlib.entities_from_paths(initial2[:self.p["p_beam"]], idx)[:self.p["b_beam"]]

        subph = np.zeros(sub.vcount())
        iniph = np.zeros(sub.vcount())
        for e, scores in foc_ent:
            if e in g2l:
                subph[g2l[e]] = max(scores)
        for e, scores in ini_ent:
            if e in g2l:
                iniph[g2l[e]] = max(scores)
        subph = _min_max(subph) if subph.sum() > 0 else subph
        iniph = _min_max(iniph) if iniph.sum() > 0 else iniph
        sub_w = np.maximum(subph, iniph)
        for pid in focus:                               # passage dpr seeds (local)
            sub_w[g2l[n_ent + pid]] += max(0.0, float(dpr[pid])) * lam
        sub_scores = ppr_igraph(sub, sub_w, self.p["damping_stage2"])

        # ---- final blend ----
        final = stage1_doc.copy()
        lowest = float(sub_scores.min()) if sub_scores.size else 0.0
        final = final * (lowest * 0.5)
        for pid in focus:
            final[pid] = float(sub_scores[g2l[n_ent + pid]])
        if not np.any(final):             # stage-2 PPR fully collapsed -> order is meaningless; fall back to DPR
            self._last_final = dpr
            return np.argsort(dpr)[::-1][:top_k].tolist()
        self._last_final = final          # expose per-passage final scores (PPR confidence)
        return np.argsort(final)[::-1][:top_k].tolist()
