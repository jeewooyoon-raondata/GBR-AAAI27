# One target per paper Table/Figure, numbered to match the paper. See scripts/REPRODUCE.md.
# Stage 1 (deterministic, no GPU, no corpus fetch) recomputes every paper artifact from the
# bundled frozen data (results/perq/, results/pools/, results/cache/, results/corpus_ner_*).
# Stage 0 (GPU/LLM/corpora, run once) regenerates those frozen artifacts from scratch.
#
#   make help        # list targets
#   make paper       # every paper table + figure, no GPU
#   make table4      # one artifact
#
# Override the interpreter if needed:  make PY=python3 table4
PY ?= python
BPT = $(PY) scripts/build_paper_tables.py

.PHONY: help paper tables figures extras numbers check cache-regen \
        table1 table2 table2-regen table3 table4 table5 table6 table6-regen table7 table8 table9 \
        table10 table11 table12 table13 table14 \
        probe grounding yield gatesens encoders diag fig2 fig3 fig4 \
        setup-gb setup-suites setup-mhrag setup-7b setup-ablation setup-singlehop

help:
	@echo "Stage 1 - no-GPU paper artifacts (everything runs from the bundle):"
	@echo "  table1..table14 (table2/table6 display frozen measurements)   diag   fig2 fig3 fig4"
	@echo "  aliases: probe(=table2) grounding(=table11) gatesens(=table12) yield(=table9)"
	@echo "  numbers (all -> analysis/PAPER_NUMBERS.txt)   check   tables   figures   paper"
	@echo "Stage 0 - optional full recompute (GPU / LLM server / fetched corpora):"
	@echo "  table2-regen table6-regen encoders cache-regen"
	@echo "  regenerate frozen artifacts: setup-suites setup-7b setup-ablation setup-singlehop setup-mhrag setup-gb"
	@echo "See scripts/REPRODUCE.md for the full target -> Table/Figure map."

# ---------------- Stage 1: no-GPU tables (from the bundled frozen data) ----------------
table1:        ; $(PY) scripts/quant_c1.py            # Table 1  diagnosis i/ii/iii (bundled pools + overlap cache)
table2:        ; @cat results/BRIDGE_INJECTION.txt    # Table 2  causal probe (frozen display)
probe-2wiki:   ; @cat results/BRIDGE_INJECTION_2WIKI.txt  # Table 2 replication on 2Wiki (frozen display)
table3:        ; $(BPT) --only table3                 # Table 3  dataset stats (bundled cache; corpora optional)
table4:        ; $(BPT) --only table4                 # Table 4  main results (Wikipedia + MultiHop-RAG)
table5:        ; $(BPT) --only table5                 # Table 5  mechanism ablation (no_chain/chain/resolve)
table6:        ; @cat results/TOKENS.txt              # Table 6  per-query token costs (frozen display)
table7:        ; $(PY) scripts/table7_gpt4o.py        # Table 7  GPT-4o generalization (frozen records; regen needs API)
table8:        ; $(BPT) --only table8                 # Table 8  backbone-scale (7B) generalization
table9:        ; $(PY) scripts/reader_yield.py        # Table 9  reader yield (recall->F1 transfer)
table10:       ; $(BPT) --only table10                # Table 10 single-hop non-regression
table11:       ; $(PY) scripts/analyze_grounding.py   # Table 11 grounding-step recovery
table12:       ; $(PY) scripts/gate_sensitivity.py    # Table 12 gate robustness (bundled pools/chains/NER index)
table13:       ; $(BPT) --only table13                # Table 13 per-cell significance
table14:       ; $(BPT) --only table14                # Table 14 MultiHop-RAG by question type
diag:          ; $(PY) scripts/diag_hops.py           # Diagnosis hop-split (bundled pools + hop-split cache)
probe:         table2                                 # alias -> Table 2
grounding:     table11                                # alias -> Table 11
gatesens:      table12                                # alias -> Table 12
yield:         table9                                 # alias -> Table 9

# ---------------- Figures (no GPU) ----------------
fig2:          ; $(PY) scripts/make_fig_c1_merged.py  # Fig 2  invisibility (+MHRAG) & recovery (bundled pools + overlap cache)
fig3:          ; $(PY) scripts/make_figures.py --fig hop      # Fig 3  hop-depth ablation
fig4:          ; $(PY) scripts/make_figures.py --fig forest   # Fig 4  GBR-SetR forest

# ---------------- Bundles ----------------
numbers:       ; $(BPT)                               # everything -> analysis/PAPER_NUMBERS.txt
check:         ; $(BPT) --check                       # cross-table shared-cell consistency
tables:        table1 table2 table3 table4 table5 table6 table7 table8 table9 table10 table11 table12 table13 table14
figures:       fig2 fig3 fig4
paper:         tables figures diag                    # full no-GPU reproduction from the bundle
extras:        encoders                               # needs GPU + fetched corpus (second-encoder study)

# ---------------- Stage 0: optional full recompute (GPU / LLM / corpora) ----------------
table2-regen:  ; CUDA_VISIBLE_DEVICES=0 $(PY) scripts/bridge_injection.py  # re-run Table 2 CE probe (GPU + full top-50 pools)
table6-regen:  ; bash scripts/run_measure.sh          # re-measure Table 6 tokens (GPU + vLLM)
encoders:      ; CUDA_VISIBLE_DEVICES=0 $(PY) scripts/embedder_invisibility.py  # second-encoder study (GPU + corpus)
cache-regen:   ; $(PY) scripts/build_repro_cache.py   # rebuild results/cache/ from fetched corpora (verification)

# ---------------- Stage 0: regenerate frozen artifacts (GPU/LLM) ----------------
setup-suites:    ; bash scripts/run_perq.sh           # main 4x3 + dense ablation -> suite_*_perq
setup-7b:        ; bash scripts/run_7b_suite.sh       # Table 8 (7B backbone)
setup-ablation:  ; bash scripts/run_chaining_ablation.sh && bash scripts/run_abl_dense.sh
setup-singlehop: ; bash scripts/run_sh_suite.sh       # Table 10
setup-mhrag:     ; bash scripts/run_mhrag.sh && bash scripts/run_mhrag_graph.sh && bash scripts/run_proprag_mhrag_suite.sh
setup-gb:        ; bash scripts/run_gb_full1000.sh && bash scripts/run_gb_allretrievers.sh
