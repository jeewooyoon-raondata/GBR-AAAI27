# Benchmark data

Six benchmarks on the standard **HippoRAG / HippoRAG2 / PropRAG 1000-query splits**.
Corpus sizes match the paper's dataset table.

| File | Category | hop | #Q | #Psg | Bundled? |
|---|---|---|---|---|---|
| `musique.json` | multi-hop | 2/3/4 | 1000 | 11656 | fetch |
| `hotpotqa.json` | multi-hop | 2 | 1000 | 9811 | fetch |
| `2wikimultihopqa.json` | multi-hop | 2/4 | 1000 | 6119 | fetch |
| `nq_rear.json` | single-hop QA | 1 | 1000 | 9633 | fetch |
| `popqa.json` | single-hop QA | 1 | 1000 | 8676 | fetch |
| `multihoprag.json` | multi-hop (news) | mixed | 2255 | 4216 | **bundled** |

Each `{name}.json` is a list of QA records; each `{name}_corpus.json` is the retrieval
corpus (`{title, text}`, with an extra `idx` for some sets). MultiHop-RAG is the only
benchmark we construct ourselves (chunking news articles into 256-word passages with
fact-level gold matching, via `scripts/build_multihoprag.py`); it ships in this repo. The
other five are public releases — drop them in here, no build step.

## Fetch the five standard sets

The multi-hop three (MuSiQue, HotpotQA, 2Wiki) are the HippoRAG release
(`github.com/OSU-NLP-Group/HippoRAG`, `reproduce/dataset/` — the same 1000-query splits are
mirrored in the PropRAG repo below, under the same filenames); the two single-hop
sets (NQ, PopQA) are the PropRAG `reproduce/dataset/` release. Place each `{name}.json` and
`{name}_corpus.json` in this `data/` directory. For example, the single-hop pair:

```bash
BASE=https://raw.githubusercontent.com/ReLink-Inc/PropRAG/main/reproduce/dataset
curl -O $BASE/nq_rear.json -O $BASE/nq_rear_corpus.json \
     -O $BASE/popqa.json   -O $BASE/popqa_corpus.json
```

## Schema notes (answer / gold-passage fields differ per dataset)

| Dataset | Answer field | Gold-passage field | Hop structure |
|---|---|---|---|
| 2wiki / hotpot | `answer` (str) | `supporting_facts` = [[title, sent_idx]] + `context` | `type` (comparison/bridge/…) |
| musique | `answer` (str) | `paragraphs` (`is_supporting`=true) | `question_decomposition` (hop chain) |
| nq_rear (NQ) | `reference` (str **list** — multiple accepted answers) | `contexts` = [{title, text}] | none (single-hop) |
| popqa (PopQA) | `possible_answers` (**JSON-encoded string** — `json.loads` again) | `paragraphs` (`is_supporting`=true) | none; subj/prop/obj fields |

Parsing gotchas, already handled in `src/common/data.py`:
- **PopQA `possible_answers` is a serialized string** — `json.loads(rec['possible_answers'])`.
- **NQ answers live in `reference` (a list)**, not `answer`; EM/F1 take the best match.
- NQ/PopQA have no `supporting_facts` / `question_decomposition` — single-hop, so they are
  the "multi-hop method does not hurt single-hop" robustness check, not bridge analysis.
