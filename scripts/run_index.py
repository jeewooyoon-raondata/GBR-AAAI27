"""Build the offline index for a retriever (extraction -> graph -> embeddings -> cache).
Dispatches by cfg["retriever"] (proprag | hipporag).

Usage:
    CUDA_VISIBLE_DEVICES=0 python -u scripts/run_index.py --config configs/proprag_2wiki.json [--limit N]
"""
# PAPER: Infrastructure — builds first-stage retriever indexes (proprag/hipporag2/hoprag)
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.common.data import load_dataset
from src.common.llm import LLMClient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="limit corpus size (smoke test)")
    ap.add_argument("--cache-name", default=None, help="override cache dir name")
    ap.add_argument("--base-url", default=None, help="override llm.base_url (multi-server lanes)")
    ap.add_argument("--force", action="store_true", help="rebuild even if cached")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    if args.base_url:
        cfg["llm"]["base_url"] = args.base_url
    retr = cfg["retriever"]

    ds = load_dataset(cfg["dataset"], limit=None)
    corpus = ds.corpus[:args.limit] if args.limit else ds.corpus
    print(f"[index] retriever={retr} dataset={cfg['dataset']} |corpus|={len(corpus)}")

    cache_name = args.cache_name or (f"{cfg['dataset']}_limit{args.limit}" if args.limit
                                     else cfg["dataset"])
    cache_path = os.path.join(cfg["cache_dir"], cache_name)
    os.makedirs(cache_path, exist_ok=True)

    if os.path.exists(os.path.join(cache_path, "meta.json")) and not args.force:
        print(f"[index] already built at {cache_path}; use --force to rebuild")
        return

    llm = LLMClient(**{k: v for k, v in cfg["llm"].items() if k != "extract_workers"})

    if retr == "proprag":
        from src.common.embedder import E5Embedder
        from src.retrievers.proprag.indexer import build_index, run_extraction
        jsonl = os.path.join(cache_path, "extractions.jsonl")
        run_extraction(llm, corpus, jsonl, workers=cfg["llm"].get("extract_workers", 8))
        embedder = E5Embedder(**cfg["embedder"])
        idx = build_index(corpus, jsonl, embedder, tau_syn=cfg["proprag"]["tau_syn"])
    elif retr == "hipporag":
        from src.retrievers.hipporag.indexer import build_offline
        idx = build_offline(corpus, cfg, cache_path, llm)
    elif retr == "hipporag2":
        from src.retrievers.hipporag2.indexer import build_offline
        idx = build_offline(corpus, cfg, cache_path, llm)
    elif retr == "hoprag":
        from src.retrievers.hoprag.indexer import build_offline
        idx = build_offline(corpus, cfg, cache_path, llm)
    else:
        raise ValueError(f"unknown retriever {retr!r}")

    idx.save(cache_path)
    print(f"[index] saved to {cache_path}")


if __name__ == "__main__":
    main()
