"""HopRAG online retrieval (LIU-Hao-2002/HopRAG, HopRetriever.py BFS variant).

retrieve-reason-prune over the logic-aware passage graph:
  1. dense seed: top `seed_k` passages by e5 cosine -> BFS queue
  2. hop loop (<= max_hop): per UNIQUE node, an LLM judges relevance to the query into
     {Relevant&Necessary, Indirectly Relevant, Completely Irrelevant} (memoized). Non-irrelevant
     nodes' neighbours (UNDIRECTED, per ref expand_logic_query) are expanded into the queue;
     irrelevant ones' neighbours are deprioritized.
  3. prune: final context = (helpful + relevant + irrelevant) bucket order, then dense-fill to top_k.

`use_llm_judge=False` reproduces the paper's LLM-free ablation (judge by cosine: >0.7 / 0.6-0.7).
Stack deviations: BGE->e5, GPT-4o-mini->Qwen2.5-14B, Neo4j->dict adjacency.
"""
from __future__ import annotations

import os
import sys
import numpy as np

from src.common.data import Passage
from src.common.registry import register
from src.retrievers.base import BaseRetriever
from src.retrievers.hoprag import prompts
from src.retrievers.hoprag.graph import HopIndex

PASSAGE_TASK = "Given a question, retrieve relevant documents that best answer the question."
_TIER = {"relevant and necessary": 0, "indirectly relevant": 1, "completely irrelevant": 2}


@register("hoprag")
class HopRAGRetriever(BaseRetriever):
    def __init__(self, config: dict, embedder, llm=None):
        self.cfg = config
        self.p = config.get("hoprag", {})
        self.embedder = embedder
        self.llm = llm
        self.cache_path = os.path.join(config["cache_dir"], config.get("cache_name", config["dataset"]))
        self.seed_k = int(self.p.get("seed_k", 20))
        self.max_hop = int(self.p.get("max_hop", 4))
        self.use_llm_judge = bool(self.p.get("use_llm_judge", True))
        self.sim_hi = float(self.p.get("sim_hi", 0.7))
        self.sim_lo = float(self.p.get("sim_lo", 0.6))
        self.idx: HopIndex | None = None
        self.texts: list[str] = []

    def index(self, corpus: list[Passage]) -> None:
        if not HopIndex.is_cached(self.cache_path):
            raise FileNotFoundError(f"No HopRAG index at {self.cache_path}. Run run_index.py first.")
        self.idx = HopIndex.load(self.cache_path)
        # patch 1: verify the cache was built with the same encoder (else seed/cosine are meaningless)
        if self.idx.embedder_model is not None:
            assert self.idx.embedder_model == self.embedder.model_name, (
                f"HopRAG cache built with embedder {self.idx.embedder_model!r} "
                f"but current embedder is {self.embedder.model_name!r}")
        else:
            print(f"[hoprag] WARNING: cache at {self.cache_path} has no embedder stamp (legacy); "
                  f"assuming {self.embedder.model_name!r}", file=sys.stderr)
        # patch 3: corpus and cached passage embeddings must align by pid (silent mismatch otherwise)
        assert self.idx.n_passages == len(corpus), (
            f"HopRAG cache has {self.idx.n_passages} passages but corpus has {len(corpus)}")
        self.texts = [p.as_text() for p in corpus]
        # reference expand_logic_query is UNDIRECTED: MATCH (dense_node)-[r]-(logic_node)
        # -> traverse both out-edges and in-edges. Build a symmetric neighbour map once.
        from collections import defaultdict
        nb = defaultdict(set)
        for s, tgts in self.idx.adj.items():
            for t in tgts:
                nb[s].add(t); nb[t].add(s)
        self.nbrs = {k: sorted(v) for k, v in nb.items()}

    def _judge(self, question: str, pid: int, sim: float) -> int:
        if not self.use_llm_judge or self.llm is None:
            return 0 if sim >= self.sim_hi else 1 if sim >= self.sim_lo else 2
        try:
            obj = self.llm.chat_json(prompts.judge_messages(question, self.texts[pid][:1200]), max_tokens=64)
            dec = (obj.get("decision") if isinstance(obj, dict) else obj) or ""
            return _TIER.get(str(dec).strip().lower(), 1)
        except Exception as e:
            print(f"[hoprag] judge failed for pid={pid}, defaulting to tier 1: {e}", file=sys.stderr)
            return 1                                      # uncertain -> indirectly relevant

    def retrieve(self, question: str, top_k: int = 10) -> list[int]:
        idx = self.idx
        q = self.embedder.encode_queries([question], task=PASSAGE_TASK)[0]
        dpr = idx.passage_emb @ q
        order = np.argsort(dpr)[::-1]
        seed = [int(p) for p in order[:self.seed_k]]

        tier_of: dict[int, int] = {}                      # judged nodes -> tier (memoized)
        queue = list(seed)
        deprioritized: list[int] = []
        for _ in range(self.max_hop):
            nxt = []
            # NOTE: BFS frontier is intentionally capped at seed_k per hop (known behavior; do not change)
            for node in queue[:self.seed_k]:
                if node not in tier_of:
                    tier_of[node] = self._judge(question, node, float(dpr[node]))
                nbrs = self.nbrs.get(node, [])            # undirected (ref expand_logic_query)
                (nxt if tier_of[node] != 2 else deprioritized).extend(nbrs)
            queue = [u for u in dict.fromkeys(nxt) if u not in tier_of]
            if len(queue) < 5:
                queue += [u for u in dict.fromkeys(deprioritized) if u not in tier_of and u not in queue]
            if not queue:
                break

        # prune: bucket by tier in BFS-visit order -> helpful+relevant+irrelevant (ref outcome[:topk])
        buckets = {0: [], 1: [], 2: []}
        for pid, t in tier_of.items():                    # tier_of preserves visit (insertion) order
            buckets[t].append(pid)
        ranked = buckets[0] + buckets[1] + buckets[2]
        for p in order:                                   # dense-fill to guarantee top_k (eval needs k)
            p = int(p)
            if p not in tier_of:
                ranked.append(p)
            if len(ranked) >= top_k:
                break
        return ranked[:top_k]
