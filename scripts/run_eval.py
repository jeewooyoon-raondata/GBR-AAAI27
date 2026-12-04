"""Evaluate a retriever: Recall@k + (optional) end-to-end QA F1/EM.

Usage:
    CUDA_VISIBLE_DEVICES=0 python -u scripts/run_eval.py --config configs/proprag_2wiki.json [--limit N] [--no-qa]
"""
# PAPER: Retriever recall@50 (Intro/Diagnosis numbers); first-stage retriever eval harness
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tqdm import tqdm

from src.common.data import load_dataset
from src.common.embedder import E5Embedder
from src.common.llm import LLMClient
from src.common.metrics import aggregate, qa_em, qa_f1, recall_at_k
from src.common.registry import build_retriever
from src.reader.qa import QAReader
import importlib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="evaluate first N queries")
    ap.add_argument("--cache-name", default=None, help="index cache dir name to load")
    ap.add_argument("--base-url", default=None, help="override llm.base_url (multi-server lanes)")
    ap.add_argument("--no-qa", action="store_true", help="skip QA reader stage")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    if args.cache_name:
        cfg["cache_name"] = args.cache_name
    if args.base_url:
        cfg["llm"]["base_url"] = args.base_url

    ds = load_dataset(cfg["dataset"], limit=args.limit)
    print(f"[eval] {ds}")

    # LLM client: used by the QA reader, and by retrievers that need it online (e.g. HippoRAG query-NER)
    llm = LLMClient(**{k: v for k, v in cfg["llm"].items() if k != "extract_workers"})

    embedder = E5Embedder(**cfg["embedder"])
    importlib.import_module(f"src.retrievers.{cfg['retriever']}.retriever")  # triggers @register
    retriever = build_retriever(cfg["retriever"], cfg, embedder, llm)
    retriever.index(ds.corpus)

    do_qa = cfg["eval"].get("do_qa", True) and not args.no_qa
    reader = QAReader(llm, top_k=cfg["eval"].get("reader_top_k", 5)) if do_qa else None

    rk = cfg["eval"].get("recall_k", 5)
    recalls, f1s, ems, records = [], [], [], []
    t0 = time.time()
    for q in tqdm(ds.queries, desc="eval"):
        ranked = retriever.retrieve(q.question, top_k=max(rk, cfg["eval"].get("reader_top_k", 5)))
        r = recall_at_k(ranked, q.gold_pids, k=rk)
        recalls.append(r)
        rec = {"qid": q.qid, "question": q.question, "answers": q.answers,
               "retrieved": ranked[:rk], "gold": sorted(q.gold_pids), f"recall@{rk}": r}
        if reader is not None:
            pred = reader.answer(q.question, [ds.corpus[pid] for pid in ranked])
            f1, em = qa_f1(pred, q.answers), qa_em(pred, q.answers)
            f1s.append(f1); ems.append(em)
            rec.update({"pred": pred, "f1": f1, "em": em})
        records.append(rec)

    elapsed = time.time() - t0
    summary = {
        "dataset": cfg["dataset"], "retriever": cfg["retriever"],
        "n_queries": len(ds.queries),
        f"recall@{rk}": aggregate(recalls),
        "qa_f1": aggregate(f1s) if f1s else None,
        "qa_em": aggregate(ems) if ems else None,
        "sec_per_query": elapsed / max(1, len(ds.queries)),
        "config": cfg,
    }
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2, ensure_ascii=False))

    os.makedirs(cfg["results_dir"], exist_ok=True)
    tag = cfg.get("cache_name", cfg["dataset"])
    out = os.path.join(cfg["results_dir"], f"{cfg['retriever']}_{tag}.json")
    json.dump({"summary": summary, "records": records}, open(out, "w"), ensure_ascii=False, indent=2)
    print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
