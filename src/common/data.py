"""Schema-aware dataset loading for the PropRAG/HippoRAG 1000-query splits.

Each dataset ships as two files under ``data/``:
  - ``{name}.json``         : list of QA records (schema differs per dataset)
  - ``{name}_corpus.json``  : list of retrieval passages ``{title, text[, idx]}``

We normalise everything into:
  Corpus  : list[Passage]    with stable integer ``pid`` == list index
  Queries : list[Query]      with question, accepted answers, and gold pids

Gold-passage matching is text-based (corpus titles are NOT unique in
musique/nq/popqa), with a title fallback for the multi-hop sets whose corpora
have unique titles. See ``data/DATASETS.md`` for the per-dataset field map.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
DATA_DIR = os.path.abspath(DATA_DIR)

DATASETS = ["2wikimultihopqa", "hotpotqa", "musique", "nq_rear", "popqa", "multihoprag"]


@dataclass
class Passage:
    pid: int
    title: str
    text: str

    def as_text(self) -> str:
        """Canonical passage string used for embedding and reader context."""
        return f"{self.title}\n{self.text}" if self.title else self.text


@dataclass
class Query:
    qid: str
    question: str
    answers: list[str]          # all accepted gold answers (>=1)
    gold_pids: set[int] = field(default_factory=set)
    meta: dict = field(default_factory=dict)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def _truthy(v) -> bool:
    # is_supporting arrives as the *string* "True"/"False" in these dumps.
    return str(v).strip().lower() in ("true", "1")


class Dataset:
    def __init__(self, name: str, corpus: list[Passage], queries: list[Query]):
        self.name = name
        self.corpus = corpus
        self.queries = queries

    def __repr__(self):
        return f"Dataset({self.name}, |corpus|={len(self.corpus)}, |queries|={len(self.queries)})"


def _load_corpus(name: str) -> tuple[list[Passage], dict[str, list[int]], dict[str, list[int]]]:
    raw = json.load(open(os.path.join(DATA_DIR, f"{name}_corpus.json")))
    corpus, by_text, by_title = [], {}, {}
    for i, r in enumerate(raw):
        p = Passage(pid=i, title=r.get("title", ""), text=r.get("text", ""))
        corpus.append(p)
        by_text.setdefault(_norm_text(p.text), []).append(i)
        by_title.setdefault(_norm_text(p.title), []).append(i)
    return corpus, by_text, by_title


def _match_gold(title: str, text: str, by_text, by_title) -> list[int]:
    """Resolve a gold paragraph to corpus pids: prefer exact text, fall back to title."""
    hit = by_text.get(_norm_text(text), [])
    if hit:
        return hit
    return by_title.get(_norm_text(title), [])


def load_dataset(name: str, limit: int | None = None) -> Dataset:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    corpus, by_text, by_title = _load_corpus(name)
    records = json.load(open(os.path.join(DATA_DIR, f"{name}.json")))
    if limit:
        records = records[:limit]

    queries: list[Query] = []
    for r in records:
        if name in ("2wikimultihopqa", "hotpotqa"):
            qid = r["_id"]
            question = r["question"]
            answers = [r["answer"]]
            # supporting_facts: [[title, sent_idx], ...]; corpus titles are unique here.
            gold_titles = {t for t, _ in r.get("supporting_facts", [])}
            # context: [[title, [sents...]], ...] -> reconstruct gold text for robust match
            ctx = {t: "".join(s) for t, s in r.get("context", [])}
            gpids: set[int] = set()
            for t in gold_titles:
                gpids.update(_match_gold(t, ctx.get(t, ""), by_text, by_title))
        elif name == "musique":
            qid = r["id"]
            question = r["question"]
            answers = [r["answer"]] + list(r.get("answer_aliases") or [])
            gpids = set()
            for p in r.get("paragraphs", []):
                if _truthy(p.get("is_supporting")):
                    gpids.update(_match_gold(p.get("title", ""), p.get("paragraph_text", ""), by_text, by_title))
        elif name == "popqa":
            qid = str(r["id"])
            question = r["question"]
            answers = json.loads(r["possible_answers"])  # serialized JSON string
            gpids = set()
            for p in r.get("paragraphs", []):
                if _truthy(p.get("is_supporting")):
                    gpids.update(_match_gold(p.get("title", ""), p.get("text", ""), by_text, by_title))
        elif name == "nq_rear":
            qid = r.get("question")  # NQ has no id field
            question = r["question"]
            answers = list(r["reference"])  # list of accepted answers
            gpids = set()
            for p in r.get("contexts", []):  # all listed contexts are gold (single-hop)
                if "is_supporting" not in p or _truthy(p.get("is_supporting")):
                    gpids.update(_match_gold(p.get("title", ""), p.get("text", ""), by_text, by_title))
        elif name == "multihoprag":
            qid = r["id"]
            question = r["question"]
            answers = list(r.get("answers") or [r["answer"]])
            gpids = set(r["gold_pids"])  # fact-level matching precomputed in prep
        else:  # pragma: no cover
            raise AssertionError(name)

        queries.append(Query(qid=qid, question=question,
                             answers=[a for a in answers if a],
                             gold_pids=gpids,
                             # multihoprag stores the type under "question_type"; keep both
                             meta={"type": r.get("type") or r.get("question_type")}))
    return Dataset(name, corpus, queries)


if __name__ == "__main__":
    import sys
    nm = sys.argv[1] if len(sys.argv) > 1 else "2wikimultihopqa"
    ds = load_dataset(nm, limit=5)
    print(ds)
    for q in ds.queries[:3]:
        print(f"  Q={q.question!r} ans={q.answers} gold_pids={sorted(q.gold_pids)} "
              f"(gold texts: {[ds.corpus[p].title for p in sorted(q.gold_pids)]})")
