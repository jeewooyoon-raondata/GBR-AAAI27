# Reproduce — one entry per paper Table/Figure

Two stages. **Stage 0** generates the frozen artifacts (LLM/GPU, run once: extraction,
queries, pools, GB chains, suites). **Stage 1** turns those frozen artifacts into each
paper Table/Figure **deterministically** (no LLM; re-running gives identical output) and
maps **1:1** to the paper. A root `Makefile` wraps every Stage-1 target.

`PY` below is the project venv: `python`. Run from the repo root.

---

## Stage 0 — prerequisites (GPU/LLM, run once) → writes `results/…`, `data/…`

| Step | Script | Produces |
|------|--------|----------|
| LLM server (14B) | `scripts/serve_14b.sh <gpu> <port>` | vLLM Qwen2.5-14B-Instruct-AWQ endpoint |
| Retriever indexes | `scripts/run_index.py <config>` | proprag/hipporag2/hoprag graph caches |
| Top-50 pools | `scripts/cache_top50_any.py <config> <N> <out>` | `results/top50_*.jsonl` |
| Corpus NER index | `scripts/build_corpus_ner.py <corpus>` | `results/corpus_ner_*.pkl` (GBR Stage 2) |
| MultiHop-RAG build | `scripts/build_multihoprag.py` | `data/multihoprag*.json` (256-word chunks) |

| GB chains (Stage 1 of method) | `scripts/run_gb_full1000.sh` (proprag), `scripts/run_gb_allretrievers.sh` (others) | `results/gb_*.jsonl` |
| Suites → frozen per-query | `scripts/run_perq.sh` (main + dense abl), `scripts/run_chaining_ablation.sh` (proprag abl), `scripts/run_mhrag.sh` / `run_mhrag_graph.sh` / `run_proprag_mhrag_suite.sh` (MHRAG), `scripts/run_sh_suite.sh` (single-hop), `scripts/run_7b_suite.sh` (7B) | `results/perq/suite_*_perq.jsonl`, `results/abl_*` |

> Benchmark data: the five Wikipedia/QA sets (MuSiQue, HotpotQA, 2Wiki, NQ, PopQA) are the
> standard HippoRAG/2 + PropRAG releases — drop their `data/{name}.json` + `{name}_corpus.json`
> in place, **no build step**. MultiHop-RAG is the only benchmark we construct ourselves
> (chunking 609 news articles + fact-level gold matching), hence the lone `build_multihoprag.py` step.
> The Stage-0 `run_*.sh` scripts serve their own vLLM and free port 8001 before starting
> (`fuser -k`); change the port in the script if it is shared on your machine.

After Stage 0, everything Stage 1 needs lives under `results/perq/`, `results/top50_*`,
`results/corpus_ner_*`, `data/multihoprag.json`. Treat `results/perq/*` as read-only.

---

## Stage 1 — paper artifacts (deterministic, 1:1)

| Paper artifact | Command | From bundle? |
|----------------|---------|--------------|
| **Table 1** — Diagnosis (i/ii/iii) | `$PY scripts/quant_c1.py` | no-GPU (bundled pools + overlap cache) |
| **Table 2** — Causal probe (bridge injection) | `cat results/BRIDGE_INJECTION.txt` (regen: `scripts/bridge_injection.py` †GPU + full pools) | no-GPU display |
| **Table 2 (2Wiki replication)** | `cat results/BRIDGE_INJECTION_2WIKI.txt` (regen: `scripts/bridge_injection_2wiki.py` †GPU + full pools) | no-GPU display |
| **Table 3** — Dataset statistics | `$PY scripts/build_paper_tables.py --only table3` | no-GPU (bundled cache) |
| **Table 4** — Main results | `$PY scripts/build_paper_tables.py --only table4` | no-GPU |
| **Table 5** — Mechanism ablation | `$PY scripts/build_paper_tables.py --only table5` | no-GPU |
| **Table 6** — Per-query token costs | `cat results/TOKENS.txt` (regen: `scripts/run_measure.sh` †server) | no-GPU display |
| **Table 7** — Frontier LLM (GPT-4o) | `$PY scripts/table7_gpt4o.py` (frozen `results/gpt4o/`) | no-GPU |
| **Table 8** — Backbone-scale (7B) | `$PY scripts/build_paper_tables.py --only table8` | no-GPU |
| **Table 9** — Reader yield (recall→F1) | `$PY scripts/reader_yield.py` | no-GPU |
| **Table 10** — Single-hop non-regression | `$PY scripts/build_paper_tables.py --only table10` | no-GPU |
| **Table 11** — What grounding recovers | `$PY scripts/analyze_grounding.py` | no-GPU (overlap stat needs corpora) |
| **Table 12** — Gate sensitivity | `$PY scripts/gate_sensitivity.py` | no-GPU (bundled pools/chains/NER index) |
| **Table 13** — Per-cell significance | `$PY scripts/build_paper_tables.py --only table13` | no-GPU |
| **Table 14** — MultiHop-RAG by question type | `$PY scripts/build_paper_tables.py --only table14` | no-GPU |
| **Diagnosis (ii)** — 2nd-encoder invisibility | `CUDA_VISIBLE_DEVICES=0 $PY scripts/embedder_invisibility.py` | Stage-0 (GPU+corpus) |
| **Diagnosis** — "the miss is the later hop" | `$PY scripts/diag_hops.py` | no-GPU (bundled pools + hop-split cache) |
| **Fig 1** — overview | manual diagram; not included in this bundle | — |
| **Fig 2** — query-invisible bridge & remedy: (a) invisibility (+MHRAG), (b) recovered-gold | `$PY scripts/make_fig_c1_merged.py` | no-GPU (bundled pools + overlap cache) |
| **Fig 3** — gain by hop depth | `$PY scripts/make_figures.py --fig hop` | no-GPU |
| **Fig 4** — Δrecall@5 forest vs SetR-ZS | `$PY scripts/make_figures.py --fig forest` | no-GPU |
| All numbers at once | `$PY scripts/build_paper_tables.py` → `analysis/PAPER_NUMBERS.txt` | no-GPU |
| Cross-table consistency check | `$PY scripts/build_paper_tables.py --check` | no-GPU |

The root `Makefile` wraps each row as `make tableN` / `make figN` (numbers match the paper);
`make paper` reproduces **every paper table and figure with no GPU and no corpus fetch**,
directly from the bundle. Aliases: `probe`=table2, `grounding`=table11, `yield`=table9,
`gatesens`=table12. The only target left outside `make paper` is `make extras`
(= the second-encoder study, which re-embeds a corpus and needs a GPU).

**Bundled derived cache (`results/cache/`).** The diagnosis targets read the corpus text
only for (a) gold-query Jaccard overlaps, (b) MuSiQue hop-to-passage mapping, and
(c) corpus sizes. Those derived quantities ship in `results/cache/`
(`overlap_*.jsonl`, `hopsplit_musique.jsonl`, `dataset_stats.json`, ~0.6 MB), so
Table 1/3/12, the hop-split, and Fig 2 run out of the box. When the Stage-0 corpora are
fetched (data/DATASETS.md), the same scripts automatically recompute from the raw text
instead — the outputs are identical — and `make cache-regen`
(`scripts/build_repro_cache.py`) rebuilds the cache for verification.

† **Table 2 regeneration** (`bridge_injection.py`) re-scores the MuSiQue top-50 pool with
the cross-encoder under the orig/bridge/control query conditions; it needs a GPU and the
full (non-slim) `results/top50_musique.jsonl` from Stage 0. The no-GPU target displays the
frozen `results/BRIDGE_INJECTION.txt`. **Table 6 regeneration** (`run_measure.sh`) calls
the LLM server to re-measure real prefill/decode token counts; the no-GPU target simply
displays the frozen `results/TOKENS.txt`. **Table 7** (GPT-4o) recomputes from the frozen
per-query records in `results/gpt4o/`; re-generating those records needs the GPT-4o API.
Every other Stage-1 target is a pure recompute from the frozen artifacts.

`build_paper_tables.py --list` prints the artifact keys; `--only k1,k2` runs several.

## Grounding-step statistics (paper: Method "Selection", Analysis "What grounding recovers", "Coverage and recovery")

`python scripts/verify_grounding_stats.py` recomputes, LLM-free from frozen artifacts:
1. chain->resolve sign test — adds gold on 32 queries vs removes on 11 (p=.002); pooled recall@5 +0.30 (bootstrap p=.0002).
2. single-hop open-gate counterfactual — leaving theta=5 on changes recall@5 by +0.4 (NQ) / +0.3 (PopQA): the theta=0 switch is not load-bearing.
3. MultiHop-RAG margin attribution — replay without Stage 2 moves recall@5 by <= +0.14 (fires ~5%): the SetR margin is attributable to chaining. The full replay reproduces the suite `gbr` pids exactly (sanity).

`python scripts/stage2_funnel.py` reproduces the residual funnel behind "the small aggregate gain reflects a small denominator": of the gold chaining misses on Dense, 68% is out-of-pool; 64% of the in-pool residual is never named in the chain; where preconditions hold, grounding recovers 63% (31/49).

Frozen inputs for both live under `results/pools/` (slim top-50 pools: pid+title only, text stripped for size; chain dumps `gb_*.jsonl`) plus the corpus NER indexes `results/corpus_ner_*.pkl`.
The frozen reference outputs ship as `results/SINGLEHOP_OPENGATE.txt`,
`results/MHRAG_RESOLVE_ATTRIBUTION.txt`, and `results/EMBEDDER_INVISIBILITY.txt`.

Glossary of internal artifact names: **A0** = plain LLM set-selection baseline (a GB
ablation without the chain constraint; the `a0_*` fields in `gb_*.jsonl`); **C1** = the
query-invisibility diagnosis of the paper's Diagnosis section (`quant_c1.py`, `figC1*`).

Note on Table 8: the 7B sweep covers the three retrievers with complete runs (PropRAG,
Dense, HopRAG), as stated in the paper; the two orphan `suite_hipporag2_*_7b_perq.jsonl`
files are from the incomplete HippoRAG2 7B sweep (2Wiki missing) and are not reported.
