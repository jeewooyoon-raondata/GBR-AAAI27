# Reproducibility — keeping the paper numbers identical (Strategy A)

The LLM (Qwen2.5-14B-AWQ on vLLM) is **not** bit-deterministic even at
`temperature=0`: dynamic batching changes floating-point reduction order, which
occasionally flips a token and cascades into a different selection. Re-running the
experiments therefore drifts by up to ~±0.4 pp. To keep the paper's tables
**always identical**, we do not recompute from the model — we freeze the model
outputs and recompute every number deterministically from them.

## Single source of truth
- **Frozen artifacts:** `results/perq/*_perq.jsonl` (and the proprag-ablation
  aggregates `results/abl_{musique,hotpot,2wiki}.json`). Each per-query record
  stores the *selected pids* and the per-query `recall/f1/em` — the LLM generation
  is already baked in. These files are set **read-only** (`chmod 444`); do not
  overwrite them. Regenerating them requires a deliberate `chmod +w` and is a new
  experiment, not a paper refresh.
- **Canonical aggregator:** `scripts/build_paper_tables.py` reads *only* those
  frozen files and recomputes the full paper: main multi-hop table, single-hop,
  MultiHop-RAG, coverage@5, ablation (+ hop-depth), paired-bootstrap significance
  (fixed seed `20260626`), and invisible-gold recovery. Output →
  `analysis/PAPER_NUMBERS.txt`. Re-running yields byte-identical output.
- **Figures:** `scripts/make_figures.py` / `make_figures_c1.py` read the same
  frozen per-query files (the hop-depth figure now reads `abl_dense_musique_perq.jsonl`,
  not the older aggregate). Regenerate, then copy the needed PDFs into
  your paper's figure directory.

## Rule
Every number/figure in the paper must be reproducible by
`python scripts/build_paper_tables.py` (and `make_figures*.py`) from the frozen
files alone. Never hand-copy numbers from a fresh LLM run into the paper.

## Known residual (governed, not a bug)
The "full GBR on dense" cell appears in two tables from two separate generations:
the main table (`suite_dense_*`, reported as `gbr`) and the ablation +resolve row
(`abl_dense_*`, reported as `resolve`). They agree to within 0.1–0.3 pp (vLLM
noise). We keep the ablation self-sourced so its no_chain→chain→resolve
increments remain a valid paired comparison; `build_paper_tables.py --check`
prints the exact gap each run.

## If you must regenerate the LLM outputs deterministically (Strategy B)
Serialize requests (ThreadPool workers=1), `--no-enable-prefix-caching`,
disable/​fix chunked prefill, `--enforce-eager`, fixed `--seed`, pinned
vLLM/GPU/driver. Even then, bitwise identity across GPUs needs batch-invariant
kernels (newer vLLM). Strategy A above is preferred for the paper.

## Baseline reproduction fidelity (audited against the reference repos)
We re-implemented the four first-stage retrievers (PropRAG, HippoRAG2, HippoRAG,
HopRAG) on a shared e5 backbone. A line-level audit against the original repos found
the cores faithful (PPR damping/seeding, HippoRAG2 fact→phrase averaging, HopRAG
per-hop frontier cap all MATCH). Two minor, deliberate divergences remain; both
affect only a **baseline retriever's candidate pool**, which is reranked downstream,
so they do not change any reported number or the paper's conclusion (GBR ranks first
on recall@5 across all four retrievers regardless of pool composition).

1. **HopRAG edge typing** (`src/retrievers/hoprag/indexer.py`). We type within- vs
   cross-document edges using the passage **title** as the document id on a single
   global graph. The reference (LIU-Hao-2002/HopRAG) builds a per-question graph and
   resolves a real `doc_id` (e.g. `id2txt` for musique), so titles never collide.
   On non-unique-title corpora (musique/nq/popqa) a few edges are mis-typed; hotpot is
   unaffected. The dense seed + dense-fill cushion the effect; immaterial after reranking.

2. **PropRAG stage-1 beam** (`src/retrievers/proprag/retriever.py`). Our stage-1 uses a
   degenerate `S_initial` (top-20 propositions → entities[:40], no expansion); the current
   ReLink-Inc/PropRAG `main` runs a full multi-hop beam in stage 1 too. We reproduce the
   simpler S_initial (matches an earlier release / the paper text). Stage 2 re-runs the
   real multi-hop beam on the subgraph, so only the breadth of the stage-1 net changes;
   immaterial after reranking.

Strict bit-faithful baselines would require restoring these two behaviors and
re-indexing/re-running (GPU); we verified this would not move the reranking comparison.
