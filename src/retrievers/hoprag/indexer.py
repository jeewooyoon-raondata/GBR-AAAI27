"""HopRAG offline indexing (LIU-Hao-2002/HopRAG, HopBuilder.py).

Per passage: 2 LLM calls generate IN-coming (answerable) + OUT-coming (pending) questions,
streamed to extractions.jsonl (resumable). Then e5-embed passages + every question, and build
directed edges by matching each OUT-question to the best IN-questions of OTHER passages via
hybrid similarity SIM = 1/2*(keyword-Jaccard + cosine)  [paper Eq.1]. Keep top-2 matches per
out-question (cross-passage; self-loops dropped).

Within-document edges (top-1, ref idxmax) + cross-document edges (top-2, ref head(2)) are
distinguished by document id = passage title (chunks of one article share a title).

Deviations from reference (noted): BGE->e5, GPT-4o-mini->Qwen2.5-14B (our fixed stack),
Neo4j->numpy/dict, PaddleNLP NER->lightweight content-word keywords, full pending x answerable
cartesian -> top-`dense_pool` dense candidates before the sparse re-score (scalability), SIM is
the paper's average form 1/2*(cos+jaccard) rather than the repo's unscaled sum (same ranking),
and the inner_ratio=0.25 global trim is omitted (inert at the repo's default max_edges_num=1e9).
"""
from __future__ import annotations

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

from src.common.data import Passage
from src.retrievers.hoprag import prompts
from src.retrievers.hoprag.graph import HopIndex

_STOP = set("the a an of in on at to is was were are be been and or for by from as with that this "
            "which who whom whose what when where why how did do does done has have had will would "
            "can could should may might it its their his her they them he she you your our we".split())


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _STOP}


def _qs(obj) -> list[str]:
    if isinstance(obj, dict):
        for k in ("questions", "Question List", "question_list", "Questions"):
            if k in obj and isinstance(obj[k], list):
                return [str(x).strip() for x in obj[k] if str(x).strip()]
    if isinstance(obj, list):
        return [str(x).strip() for x in obj if str(x).strip()]
    return []


def _extract_one(llm, p: Passage) -> dict:
    text = p.as_text()
    err = False
    try:
        inc = _qs(llm.chat_json(prompts.incoming_question_messages(text), max_tokens=512))
    except Exception as e:
        inc = []; err = True
        print(f"[hoprag-index] incoming-question extraction failed for pid={p.pid}: {e}", file=sys.stderr)
    try:
        out = _qs(llm.chat_json(prompts.outgoing_question_messages(text), max_tokens=512))
    except Exception as e:
        out = []; err = True
        print(f"[hoprag-index] outgoing-question extraction failed for pid={p.pid}: {e}", file=sys.stderr)
    rec = {"pid": p.pid, "incoming": inc, "outgoing": out}
    if err:
        rec["error"] = True   # patch 4: mark failure so resume retries instead of caching empties
    return rec


def run_extraction(llm, corpus: list[Passage], jsonl_path: str, workers: int = 8) -> None:
    os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
    done = set()
    if os.path.exists(jsonl_path):
        for line in open(jsonl_path):
            try:
                rec = json.loads(line)
            except Exception:
                continue
            # patch 4: records flagged as failures are NOT counted as done -> retried this run
            if rec.get("error"):
                done.discard(rec["pid"])
                continue
            done.add(rec["pid"])
    todo = [p for p in corpus if p.pid not in done]
    if not todo:
        print(f"[hoprag-index] extraction already complete ({len(done)} passages)")
        return
    print(f"[hoprag-index] generating questions for {len(todo)} passages ({len(done)} cached), workers={workers}")
    with open(jsonl_path, "a") as fout, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_extract_one, llm, p): p for p in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="hoprag-extract"):
            p = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:
                # patch 4/5: mark as error so resume retries; make the failure visible
                rec = {"pid": p.pid, "incoming": [], "outgoing": [], "error": True}
                print(f"[hoprag-index] extraction worker failed for pid={p.pid}: {e}", file=sys.stderr)
            fout.write(json.dumps(rec) + "\n"); fout.flush()


def build_index(corpus: list[Passage], jsonl_path: str, embedder, cfg: dict) -> HopIndex:
    hp = cfg.get("hoprag", {})
    cross_top = int(hp.get("cross_top", 2))          # cross-document edges per out-question (ref head(2))
    within_top = int(hp.get("within_top", 1))        # within-document edges per out-question (ref idxmax -> top-1)
    dense_pool = int(hp.get("dense_pool", 30))       # dense candidates before sparse re-score
    recs = {}
    for line in open(jsonl_path):
        r = json.loads(line); recs[r["pid"]] = r
    pid_index = {p.pid: i for i, p in enumerate(corpus)}
    # Reproduction note (baseline fidelity): we use passage TITLE as the document id on a
    # single global graph. The reference (LIU-Hao-2002/HopRAG) builds a per-question graph
    # and resolves doc_id via a real id lookup (e.g. id2txt for musique), so titles never
    # collide there. On non-unique-title corpora (musique/nq/popqa) this can mis-type a few
    # within- vs cross-doc edges; immaterial after reranking. See analysis/REPRODUCIBILITY.md.
    doc_of = [p.title or f"__doc{i}" for i, p in enumerate(corpus)]   # title == document id (chunks share it)
    n = len(corpus)

    print("[hoprag-index] embedding passages ...")
    passage_emb = embedder.encode_passages([p.as_text() for p in corpus], show=True)

    # collect questions
    out_q, out_owner, out_kw = [], [], []
    in_q, in_owner, in_kw = [], [], []
    for p in corpus:
        r = recs.get(p.pid)
        if not r:
            continue
        ci = pid_index[p.pid]
        for q in r.get("outgoing", []):
            out_q.append(q); out_owner.append(ci); out_kw.append(_keywords(q))
        for q in r.get("incoming", []):
            in_q.append(q); in_owner.append(ci); in_kw.append(_keywords(q))
    print(f"[hoprag-index] {len(out_q)} out-questions, {len(in_q)} in-questions")

    adj: dict[int, set] = {}
    if out_q and in_q:
        print("[hoprag-index] embedding questions ...")
        out_emb = embedder.encode_passages(out_q, show=True)
        in_emb = embedder.encode_passages(in_q, show=True)
        in_owner_arr = np.asarray(in_owner)
        print("[hoprag-index] building edges (hybrid match) ...")
        CH = 1024
        for s in tqdm(range(0, len(out_q), CH), desc="hoprag-edges"):
            block = out_emb[s:s + CH] @ in_emb.T            # (b, Nin) dense cosine
            for r in range(block.shape[0]):
                oi = s + r
                src = out_owner[oi]
                cand = np.argpartition(block[r], -min(dense_pool, block.shape[1]))[-dense_pool:]
                okw = out_kw[oi]
                scored = []
                for j in cand:
                    tgt = int(in_owner_arr[j])
                    if tgt == src:
                        continue                            # self-loop
                    jac = (len(okw & in_kw[j]) / len(okw | in_kw[j])) if (okw or in_kw[j]) else 0.0
                    scored.append((0.5 * (float(block[r, j]) + jac), tgt))
                scored.sort(key=lambda x: x[0], reverse=True)
                w_kept, c_kept = [], []                      # within-doc top-1 + cross-doc top-2 (ref create_edge)
                for _sc, tgt in scored:
                    if doc_of[tgt] == doc_of[src]:
                        if len(w_kept) < within_top and tgt not in w_kept:
                            w_kept.append(tgt)
                    elif len(c_kept) < cross_top and tgt not in c_kept:
                        c_kept.append(tgt)
                    if len(w_kept) >= within_top and len(c_kept) >= cross_top:
                        break
                kept = w_kept + c_kept
                if kept:
                    adj.setdefault(src, set()).update(kept)

    adj_list = {k: sorted(v) for k, v in adj.items()}
    nedges = sum(len(v) for v in adj_list.values())
    print(f"[hoprag-index] graph: {n} nodes, {nedges} directed edges "
          f"(avg out-deg {nedges / max(1, len(adj_list)):.2f})")
    return HopIndex(n_passages=n, passage_emb=passage_emb, adj=adj_list,
                    embedder_model=getattr(embedder, "model_name", None))   # encoder-identity stamp (patch 1)


def build_offline(corpus: list[Passage], cfg: dict, cache_path: str, llm) -> HopIndex:
    from src.common.embedder import E5Embedder
    jsonl = os.path.join(cache_path, "extractions.jsonl")
    run_extraction(llm, corpus, jsonl, workers=cfg["llm"].get("extract_workers", 8))
    embedder = E5Embedder(**cfg["embedder"])
    return build_index(corpus, jsonl, embedder, cfg)
