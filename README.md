# Grounded-Bridge Reranking (GBR)

Code and frozen artifacts for *"Reranking Misses the Bridge: Diagnosing Multi-Hop RAG
Failures with Grounded-Bridge Reranking."*

**Jeewoo Yoon, Seong Choi, Jinyoung Han** — AAAI-27 (Main Technical Track).
An extended version with Appendices A–J is available on arXiv
([arXiv:2612.06892](https://arxiv.org/abs/2612.06892)) and as
`paper/gbr_extended.pdf` in this repository. Paths are repo-relative; configure
your own LLM endpoint and cache directory (see *Setup*).

```bibtex
@inproceedings{yoon2027gbr,
  title     = {Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures
               with Grounded-Bridge Reranking},
  author    = {Yoon, Jeewoo and Choi, Seong and Han, Jinyoung},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial
               Intelligence (AAAI-27)},
  year      = {2027}
}
```

Extended version (arXiv preprint):

```bibtex
@misc{yoon2026gbr_extended,
  title         = {Reranking Misses the Bridge: Diagnosing Multi-Hop RAG
                   Failures with Grounded-Bridge Reranking},
  author        = {Yoon, Jeewoo and Choi, Seong and Han, Jinyoung},
  year          = {2026},
  eprint        = {2612.06892},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.06892}
}
```

GBR is a **training-free, post-retrieval reranker** for multi-hop RAG. Our diagnosis
shows that standard rerankers fail on the *bridge* passage — the later-hop evidence that
is relevant to an intermediate entity rather than to the query, shares few surface terms
with it, and is therefore ranked deep in the pool. GBR makes the bridge explicit in two
stages:

- **Stage 1 — Grounded Bridge (one LLM call).** The model emits a citation-bearing
  reasoning chain τ over the candidate pool: it decomposes the question into ordered hops
  and cites which passage supports each hop, including bridge passages that do not contain
  the query's keywords.
- **Stage 2 — Entity grounding (LLM-free, optional).** The entities named in τ are grounded
  against a precomputed **named-entity index** φ (passage → entity set) with global document
  frequency `df`. A specificity gate `1 ≤ df(e) ≤ θ` (θ=5) keeps only discriminative bridge
  entities; up to `a`=1 pool passage carrying such an entity is promoted into the top-k.
  No graph, no second LLM call, no training. Stage 2 promotes passages already in the pool,
  so GBR remains a **fixed-pool** reranker.

GBR is evaluated on **4 first-stage retrievers** (PropRAG, Dense, HopRAG, HippoRAG2)
against **4 rerankers** (base top-k, BGE-reranker-large, RankGPT@14B, SetR-ZS) across
**6 benchmarks** (MuSiQue, HotpotQA, 2WikiMultiHopQA, NQ, PopQA, MultiHop-RAG).

## Backbone

| role | model |
|---|---|
| embedder | `intfloat/multilingual-e5-large-instruct` (1024-d) |
| reasoning / reader LLM | `Qwen/Qwen2.5-14B-Instruct-AWQ` (local vLLM); a 7B variant and GPT-4o are used only for the backbone-generalization study |
| grounding NER | spaCy `en_core_web_sm` |

`N`=50 (pool), `k`=5 (selected), `θ`=5, `a`=1, min. entity length 4 — one fixed setting,
no per-dataset tuning.

## Reproduction

The repository separates a **deterministic, no-GPU** reproduction from the **generation**
that produced its inputs.

- **Stage 1 — paper artifacts (deterministic, no GPU).** Every reported number is recomputed
  from *frozen per-query records* in `results/perq/` (each record already stores the selected
  passage ids and its per-query recall/F1/EM). Re-running is deterministic — the LLM is never
  re-invoked. This is what the bundled data supports out of the box.
- **Stage 0 — generation (GPU / LLM, run once).** Regenerates those frozen records: retriever
  indexes, top-50 pools, corpus named-entity indexes, GBR chains, and the evaluation suites.
  Needs the embedder (GPU) and a vLLM endpoint.

```bash
pip install -r requirements.txt   # deterministic reproduction needs only the Stage-1 block
python -m spacy download en_core_web_sm   # NER model for the grounding-statistics scripts
make help                         # list every target with its paper artifact
make paper                        # all no-GPU tables + figures from the bundled data
make numbers                      # dump every number -> analysis/PAPER_NUMBERS.txt
make check                        # cross-table consistency check (shared cells agree)
```

Single artifacts also run standalone (e.g. `make table5` for the ablation, `make grounding`,
`make yield`). `scripts/REPRODUCE.md` gives the exact target → Table/Figure map, and
`analysis/PAPER_NUMBERS.txt` holds the expected output to diff against.

### What reproduces with no GPU (`make paper`)

**Every table and figure in the paper**, from the bundled data alone — no GPU, no LLM,
no corpus download:

- the query-invisibility diagnosis (Table 1), causal probe (Table 2, frozen display),
  dataset statistics, gate-robustness sweep, hop-split diagnosis, and the diagnosis
  figure (Fig 2) — via the small derived cache under `results/cache/` (gold-query
  overlaps, hop-to-passage mapping, corpus sizes; ~0.6 MB),
- main multi-hop results (Wikipedia + MultiHop-RAG), single-hop non-regression,
- the mechanism ablation (no-chain → chain → resolve) and grounding-step recovery,
- per-query token costs, the GPT-4o and 7B backbone-scale studies, reader-yield,
- per-cell significance, and the MultiHop-RAG question-type breakdown,
- the hop-depth and forest figures,
- the grounding-step statistics quoted in the paper (chain-to-resolve sign test, the
  single-hop open-gate counterfactual, the MultiHop-RAG margin attribution, and the
  residual funnel): `python scripts/verify_grounding_stats.py` and
  `python scripts/stage2_funnel.py`, from the slim frozen pools under `results/pools/`.

### Optional full recompute (GPU / corpora)

With the public benchmark corpora fetched (`data/DATASETS.md`), the diagnosis targets
recompute from raw text instead of the cache (identical outputs; verify the cache itself
with `make cache-regen`). With a GPU and the vLLM server, `make table2-regen` /
`make table6-regen` re-measure the causal probe and token costs, `make extras` runs the
second-encoder study (re-embeds a corpus), and the `setup-*` targets regenerate every
frozen artifact from scratch.

The bundle ships `results/perq/` (frozen per-query records), `results/cache/` (derived
diagnosis cache), `results/corpus_ner_*.pkl` (grounding indexes), `results/pools/` (slim
top-50 pools -- pid+title only -- and the frozen GBR chain dumps), `results/TOKENS.txt`,
the ablation aggregates, and the self-constructed MultiHop-RAG benchmark under `data/`.

## Setup (Stage 0 — full pipeline)

Benchmark data is **not bundled** (it is large and, for five of six benchmarks, already
publicly released). See `data/DATASETS.md` for how to place each `data/{name}.json` and
`data/{name}_corpus.json`. MultiHop-RAG is the one benchmark we construct ourselves and it
*is* bundled.

1. Serve the reasoning/reader LLM (vLLM): `bash scripts/serve_14b.sh <gpu> <port>`, then
   point each config's `llm.base_url` at it (default `http://localhost:8001/v1`).
2. Caches and results are written under repo-relative `./cache/<retriever>/` and
   `./results/` (override `cache_dir` / `results_dir` in each `configs/*.json`).
3. Regenerate the frozen artifacts with the Stage-0 targets:
   `make setup-suites setup-7b setup-ablation setup-singlehop setup-mhrag setup-gb`.

## Layout

```
src/common/       data, embedder, llm, ppr, metrics, registry          (shared infra)
src/retrievers/   proprag/ dense/ hoprag/ hipporag/ hipporag2/          (4+1 backbones;
                  hipporag/ (v1) and scripts/run_eval.py are extra harness, not used for
                  any reported number)
src/reader/qa.py  QA reader (top-k passages -> short answer)
scripts/          grounded_bridge_rerank.py (GBR Stage 1), suite_qa.py (5-reranker harness),
                  build_corpus_ner.py (Stage-2 index), build_paper_tables.py + make_figures*.py
                  (no-GPU recompute), analyze_grounding / reader_yield / gate_sensitivity /
                  embedder_invisibility / diag_hops (analyses), run_*.sh (Stage-0 generation)
configs/          per-(retriever, dataset) JSON
results/perq/     frozen per-query records (read-only; the reproduction core)
data/             MultiHop-RAG (bundled) + DATASETS.md for the other five
Makefile          one target per paper Table/Figure
```

## Fidelity

`FIDELITY.md` and `analysis/REPRODUCIBILITY.md` document how each retriever baseline was
reproduced against its original release, the two known (immaterial) implementation
deviations, and the model substitutions relative to each baseline's paper. Absolute scores
sit below the largest published systems because of a smaller embedder/LLM; the diagnosis
and the GBR gains are what the paper claims and what these artifacts reproduce.

## License

Code is released under the MIT license (see `LICENSE`). Benchmark-derived data under
`data/` and `results/` are for research reproduction only and retain the terms of their
original sources (see the data notice in `LICENSE`).
