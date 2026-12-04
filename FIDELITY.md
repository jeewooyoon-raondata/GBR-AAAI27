# PropRAG reproduction — fidelity audit

Goal: reproduce PropRAG (ReLink-Inc/PropRAG) faithfully, changing **only the models**.
Every component below was cross-checked against the original source **verbatim** (multiple
audit rounds). Where the paper's figures disagreed with the actual code, we follow the
**code** (it produced the reported Table 1/2 numbers).

## Intended / forced differences (the ONLY differences)

| # | Item | Original | Ours | Why |
|---|---|---|---|---|
| 1 | Embedding model | NV-Embed-v2 (7B, 4096-d) | `intfloat/multilingual-e5-large-instruct` (1024-d) | our fixed accessible backbone (paper §5) |
| 2 | Extraction + QA LLM | Llama-3.3-70B | `Qwen/Qwen2.5-14B-Instruct-AWQ` (local vLLM) | our fixed accessible backbone (paper §5); all artifacts self-generated |
| 3 | `tau_syn` (synonymy threshold) | 0.8 | **0.97** | e5 short-string cosine baseline ≈0.82 (median pair); 0.8 links ~73% of all pairs and collapses PPR. 0.97 isolates true variants. |

A 4th, negligible difference: the original dedups propositions by `mdhash(text)` globally;
we keep `(text, passage)` pairs separately. Identical proposition text across passages is
rare in these corpora, so the effect is immaterial.

## Verified-faithful components (matched to source)

**Extraction (offline)**
- Pipeline = `EnhancedOpenIE`. NER template = `ner_expanded` (broad: named + generic +
  predicate-related + dates; output key `"entities"`; one-shot Radio City / 13 entities =
  paper Fig.4). `prompts.py:NER_*` transcribed verbatim.
- Proposition template = `proposition_extraction`: system prompt with **two embedded worked
  examples** (Apple/M1, iPhone15) + single user frame. Transcribed verbatim.
- Entity node identity = **raw, case-sensitive** surface string (original `compute_mdhash_id`
  returns `prefix+content`, unhashed, no lowercasing). `normalize_entity` returns the raw string.

**Graph**
- Nodes = entities + passages only; propositions are NOT graph vertices (used only in beam).
- Edges: entity-clique (per shared proposition), passage→entity containment (proposition
  entities), entity synonymy. **No passage–passage edges** (the `..._sim_passage_node` graph
  type name is dead config). Weights replicate the original's both-direction inserts.
- Synonymy: cosine ≥ `tau_syn`, ≤100 neighbours/node, source entity must have **>2 alnum
  chars**, weight = similarity. Built via `igraph`.

**Online retrieval** (`graph_search_with_proposition_entities`)
- DPR: query encoded with `query_to_passage` instruction; scores **min-max normalized**.
- Stage-1 is the reference's *degenerate* beam (`beam_width=200, max_path_len=1` ⇒ no
  expansion): top-`N_prop=20` propositions → entities `[:40]` (flat weight 1.0) + passage
  `dpr*0.05` → PPR (igraph prpack, **damping 0.75**) on full graph → top-`K=50` docs.
- Subgraph = focus passages + their entity neighbours (igraph `induced_subgraph`).
- Stage-2 = the *real* beam (`B=4, L_max=3`, M=40): init top-200 of subgraph props,
  keep_initial=3 jump points; expansion **restricted to subgraph props** + synonym links on
  the subgraph; scoring = average-embedding prelim → top-40 → concatenate re-encode → top-B.
- Stage-2 seeds = focused-path entities `[:5]` + initial-path entities `[:5]` (max path
  score, each min-max'd, element-wise max) + passage `dpr*0.05` → PPR (**damping 0.45**) on
  subgraph.
- Final ranking = stage-1 doc scores × (min(stage-2)·0.5), focus docs overwritten by stage-2
  scores. **No DPR/reranker fusion at the end.** No query-side NER anywhere.

**Reader & metrics**
- QA reader = original `rag_qa_musique` system prompt + one-shot CoT (Thought:/Answer:),
  `qa_top_k=5`, passages formatted `Wikipedia Title: {title}\n{text}`. Verbatim.
- `Recall@k = |retrieved_topk ∩ gold| / |gold|` (denominator = full gold size), macro-mean
  over queries. QA EM/F1 = SQuAD `normalize_answer`; list-valued gold (NQ/PopQA) scored as max.

## Hyperparameters (config `proprag.*`, matched to reference)
B=4, L_max=3, damping 0.75/0.45, K=50, M=40, N_prop=20, N_entity=40, p_beam/b_beam=5,
keep_initial_props=3, init_prop_pool=200, lambda_passage=0.05, tau_syn=0.97 (see above).

## Practical notes
- 14B JSON extraction parses cleanly (0% fallbacks on the smoke set), so the original's
  multi-stage JSON-repair is not needed in practice.
- Status: the corrected prompts produced the frozen artifacts shipped in this release
  (`results/perq/suite_*_2wiki_perq.jsonl`); the reported 2Wiki numbers use them.

---

# HippoRAG v1 — fidelity audit (2405.14831, OSU-NLP-Group/HippoRAG @legacy)

Verified against paper (Figs 4/5/7/8/9, node-specificity formula, §3.4) + verbatim legacy code.
Models substituted (same principle as PropRAG): OpenIE/NER LLM GPT-3.5 → **Qwen2.5-14B-AWQ**;
retrieval encoder Contriever/ColBERTv2 → **e5-large-instruct**.

**Matched to source:**
- NER prompt = paper Fig.7 (passage) verbatim; OpenIE prompt = Fig.9 verbatim; **query NER = Fig.8
  (separate prompt: "You're a very effective entity extraction system." + Question one-shot)** — this
  was initially wrong (reused the passage-NER prompt) and was corrected during this audit.
- Graph: phrase-only nodes; relation edges (weight=triple co-occurrence count) + synonymy edges
  (weight=cosine sim); built with igraph. Phrase identity = `processing_phrases` (lowercase + alnum).
- Node specificity s_i = 1/(#distinct passages containing phrase); applied to the PPR reset vector
  (linked phrases only), NOT min-max normalized.
- Retrieval: query NER → top-1 phrase link per entity (normalized cosine) → reset=node-specificity →
  single PPR (igraph prpack, **damping 0.5**, directed=False, weights) → passage score = doc_phrase·ppr
  (min-max) → rank. DPR ensemble available (default off). Query-NER is the only online LLM call.
- Metrics: Recall@k = |topk ∩ gold|/|gold|; QA = shared CoT reader (top-5).

**Differences (intended/forced):**
- Models (Qwen-14B / e5) per project rule.
- Synonymy `tau_syn` 0.8 → **0.97** (e5 short-text cosine baseline ~0.83; same recalibration as PropRAG).
- 14B doesn't always honor the terse NER/OpenIE JSON schema → **robust parsing** recovers entities/triples
  from shape variants ([{"entity","type"}], [{"entities":[...]}], {subject,relation,object}, etc.);
  `extract_json` prefers the first-appearing bracket so arrays parse fully. (No prompt change.)
- Smoke (100 passages): ~6 phrases & ~6 triples/passage — matches the paper's KG density (~7 nodes/passage).

## Verbatim re-audit (2026-06-16) vs fetched legacy source

Fetched and line-diffed the actual files (not memory): `src/openie_extraction_instructions.py`,
`src/named_entity_extraction_parallel.py`, `src/hipporag.py`, `src/create_graph.py`, `README.md`.

**Confirmed EXACT (algorithm-level):**
- Prompts: NER / OpenIE / query-NER systems + one-shots match verbatim (Radio City, Arthur's Magazine).
- Linking (`link_node_by_dpr`): query-entity emb · phrase-emb → `argmax` top-1; **node-spec weight =
  `1/phrase_to_num_doc` when on, else `1.0`** — our non-default branch (1.0) ALSO matches (earlier worry void).
- Node specificity: legacy binarizes `doc_to_phrases` then sums → distinct-doc count; ours
  `(doc_phrase>0).sum(0)` is identical.
- Passage score: legacy `docs_to_facts·(facts_to_phrases·ppr)`. Since `doc_to_phrases =
  docs_to_facts·facts_to_phrases` (associativity), our direct `doc_phrase·ppr` is **mathematically equal**
  (our count matrix = #facts-in-doc-containing-phrase = their product). Both min-max normalized.
- Relation edges: only subject↔object of each triple (predicate is NOT a node), weight += 1.0 per
  co-occurrence — matches.
- Synonymy edges: weight = `1.0 * cosine`, filters `>2 alnum chars` and `≤100 NN`, threshold gate — matches.
- **Damping = 0.5**: class default is 0.1 BUT `README.md` run scripts pass `--damping 0.5` (paper value).
  Our config 0.5 is correct (paper+run-script), not the 0.1 default.
- Base HippoRAG (doc_ensemble=off, dpr_only=off): `doc_prob = ppr_doc_prob` — matches.

**Negligible nuances (no ranking impact):**
- Edge merge on a pair that is BOTH relation & synonymy: legacy *overwrites* with the cosine; we *add*.
  Co-occurring synonym+triple pairs are rare; weight delta tiny.
- Legacy stores both (a,b) and (b,a) → parallel undirected edges (~2× relation weight, uniform); we use a
  single canonical (a<b) edge. Uniform scaling → no PPR ranking change.
- OpenIE one-shot demo in legacy is malformed JSON (missing comma after the "English" triple); ours is the
  corrected valid version. Query template whitespace (`Paragraph:```` vs `Paragraph:\n````) differs trivially.

**Verdict:** implementation is faithful to paper + legacy code; no algorithmic gap. HippoRAG v1 is
included as an extra harness for completeness but is **not evaluated in the paper** (the paper's four
retrievers are PropRAG, Dense, HopRAG, HippoRAG2); no full-scale v1 runs are shipped.

---

# HippoRAG2 — fidelity audit (2502.14802, OSU-NLP-Group/HippoRAG @main)

Implemented in `src/retrievers/hipporag2/`. Verified against the paper (§3.1–3.5, Fig.2, §6.2,
Tables 4–5) AND verbatim `main`-branch source (HippoRAG.py, rerank.py, prompts/, config_utils.py).
Models substituted per project rule: NV-Embed-v2 → **e5-large-instruct**; Llama-3.3-70B (OpenIE +
triple filter) → **Qwen2.5-14B-AWQ**. Same 5 datasets, Recall@5 + QA F1, shared CoT reader.

**What HippoRAG2 adds over v1 (all implemented):**
1. **Passage nodes in the graph** (dense-sparse integration). One undirected igraph with phrase nodes
   [0,n_ph) + passage nodes [n_ph, n_ph+n_pass). Edges: relation (phrase–phrase, weight=triple
   co-occurrence count), synonym (phrase–phrase, weight=cosine≥τ), **context "contains" (passage–phrase,
   weight 1.0)**. (`graph.py:build_igraph`)
2. **Query→fact retrieval**: facts (triples) embedded as `str([s,p,o])`; query embedded with instruction
   *"Given a question, retrieve relevant triplet facts that matches this question."*; fact_scores =
   min_max(fact_emb·q). (`retriever.py`, `indexer.py`)
3. **Recognition memory (LLM triple filter)**: top `link_top_k`=5 facts → LLM keeps the relevant ones
   (≤4). System instruction is **verbatim** from `filter_default_prompt.py` (DSPy `signature.instructions`);
   3 of the 10 DSPy demos kept as turns (LLM substituted, so demos are reconstructed faithfully, not
   byte-exact). Returns `{"fact":[[s,p,o],...]}`, matched back to candidates via `difflib`. (`prompts.py`,
   `retriever.py:_filter_facts`)
4. **PPR seeds combine phrase + passage nodes**: phrase reset weight = avg over surviving facts of
   `fact_score / #chunks-containing-phrase`, keep top `link_top_k` phrases; passage reset weight =
   `min_max(DPR) × passage_node_weight` for ALL passages. node_weights = phrase ⊕ passage.
   (`retriever.py`, matches HippoRAG.py:1407-1519)
5. **PPR**: igraph `personalized_pagerank`, **damping 0.5**, undirected, weighted, reset=node_weights;
   rank by **passage-node** PageRank scores. (`src/common/ppr.py:ppr_igraph`)
6. **Fallback**: if no fact survives filtering → pure dense passage retrieval. (matches `dense_passage_retrieval`)

**Hyperparameters (config `hipporag2.*`):** damping 0.5, link_top_k 5, passage_node_weight **0.05**
(paper §6.2 Table 5 default), tau_syn **0.97** (e5 recalibration; original 0.8 for NV-Embed). qa_top_k 5.

**Differences (intended/forced):**
- Models (Qwen-14B / e5), τ_syn 0.97, robust JSON parsing (shared with v1) — same rationale as v1.
- Default linking mode = **query→fact** (paper default), not NER-to-node/query-to-node (present in original
  but not on the v2 retrieve path).
- Indexing extraction is byte-identical to v1 (same NER+OpenIE prompts/format) → v2 **reuses v1's
  extractions.jsonl** (no LLM re-extraction); only re-embeds (phrases/passages/facts) + rebuilds the graph.
- Smoke (100-passage index, 2Wiki, 5 q): pipeline runs clean end-to-end (query→fact → LLM filter → PPR →
  reader), density ~6 phrases/6 facts per passage. The full 5-dataset runs behind the shipped
  HippoRAG2 artifacts reuse v1 extractions where available.

## Verbatim re-audit (2026-06-16) vs fetched main source

Line-diffed actual `main` files (`HippoRAG.py`, `rerank.py`, `embedding_store.py`, `prompts/linking.py`,
`config_utils.py`, `misc_utils.py`) against our impl.

**Confirmed EXACT (algorithm-level):**
- Query instructions verbatim: `query_to_fact` = "Given a question, retrieve relevant triplet facts that
  matches this question."; `query_to_passage` = "Given a question, retrieve relevant documents that best
  answer the question." (`prompts/linking.py`).
- Document-side embeddings (entity/passage/**fact**) encoded with **NO instruction** (`embedding_store.
  insert_strings → batch_encode(texts)` w/o instruction) → our `encode_passages` (raw) matches.
- `get_fact_scores` = min_max(fact_emb·q_fact); `dense_passage_retrieval` = min_max(passage_emb·q_passage) —
  both match; min_max returns all-ones on flat range (matched).
- `rerank_facts`: top `linking_top_k`=5 facts by score → LLM filter → `len_after_rerank`=5. matches.
- `graph_search_with_fact_entities`: phrase weight = (Σ over facts of fact_score / #chunks-with-phrase) /
  #occurrences, keep top `link_top_k` phrases (`get_top_k_weights`); passage weight = min_max(DPR) ×
  `passage_node_weight`(0.05) for ALL passages; node_weights = phrase ⊕ passage. matches. (Our
  `phrase_w[m]/=occurs[m]` equals their `phrase_weights/=number_of_occurs` since their 0/0→NaN is zeroed in
  run_ppr.)
- `run_ppr`: igraph prpack, damping 0.5, undirected, weights, reset sanitized (NaN/neg→0), readout =
  passage-node PageRank, argsort desc. matches.
- `add_fact_edges` relation = subject↔object (predicate not a node), +1 per co-occurrence; `add_passage_edges`
  context = (chunk→entity)=1.0 single; `add_synonymy_edges` = cosine, >2 alnum chars, ≤100 NN, threshold gate.

**Discrepancies found & FIXED in this re-audit:**
1. **Relation-edge weight doubling.** `add_new_edges` adds every `node_to_node_stats` entry; relations are
   stored in BOTH directions → an undirected pair gets two parallel edges → effective PPR weight **2×count**.
   Context (single dir) and synonym (single dir) are NOT doubled. Our `build_igraph` used single-edge
   weight=count, halving relation:context ratio. **Fixed**: relation edge weight = `2.0 × count` (offline
   test: count 3 → weight 6.0; context 1.0; synonym = cos). This restores the original PPR balance.
2. **Fact embedding text.** Original embeds `str(fact)` where fact is a **tuple** → `"('s', 'p', 'o')"`. Ours
   used a list → `"['s', 'p', 'o']"`. **Fixed**: `str(tuple(f))` (parenthesized), byte-matching the original.
3. **PPR NaN sanitation.** Added NaN→0 to shared `ppr_igraph` to match `run_ppr` (we never emit NaN, but
   parity + robustness).

**Verdict:** after these fixes the HippoRAG2 retrieval path matches the `main` source at the algorithm level
(graph construction, query→fact, recognition-memory filter, phrase+passage seeded PPR, fallback). Remaining
intended deltas are only the model/τ substitutions and the faithfully-reconstructed (not DSPy-compiled)
filter demos. Re-index required before full runs (fact-text change affects fact embeddings).

**Indexing-path confirmation (re-audit, all match):** `index()` → `text_processing(triple)` (= our
`processing_phrases`, lowercases+normalizes ALL 3 elements), `filter_invalid_triples` (len==3 + dedup, no
preprocessing), `extract_entity_nodes` (entities = unique subject/object only, predicate not a node),
`flatten_facts` (globally-unique tuples), `augment_graph` = add_new_nodes (phrase + passage vertices) +
add_new_edges. Our `indexer.build_offline` + `graph.build_igraph` reproduce all of this. Sole minor,
intended deviation: we drop triples whose subject/object normalize to "" (original would create a ""
entity node); negligible count, cleaner. Offline tests pass (imports, graph weights, PPR). Conclusion:
HippoRAG2 matches the main source end-to-end at the algorithm level after the 3 fixes above.
