# Bilingual retrieval · 2026-12-13

[GitHub Actions job](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48999702629/job/150713225648) · [400 source records, both index files and raw rankings](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48999702629/artifacts/16627532100)

## Activate the corpus

Use a full Python environment with `requirements.txt`. From the repository root, with an authenticated GitHub CLI, run:

```sh
python scripts/setup_retrieval.py --model-source hf-mirror
```

Alternatively, download the linked ZIP and pass `--input path/to/bilingual-index.zip`. This avoids the GitHub CLI. The default model source is Hugging Face. To use ModelScope, install `modelscope` and choose `--model-source modelscope`. The model runs locally. No upload is needed.

The installer checks the original artifact's SHA-256, unique IDs and source metadata, builds a 400 × 512 BGE index, executes two smoke queries, then activates `knowledge/expanded.jsonl`. Restart the app and MCP server. A custom `KB_CORPUS` overrides automatic selection. Without installed data, a clean checkout contains 40 teaching records. An expired artifact can be replaced for exploratory use by running `python scripts/10_expand_corpus.py --target 400` and then `python scripts/03_build_kb.py`. A fresh harvest differs from the benchmark and should be evaluated separately.

## Results

The same 100 development questions as in [the original comparison](verification-20261212.md) measure retention of teaching record IDs. Hit@5 means at least one original reference ID was found. Coverage of additional relevant articles needs separate judgments.

| Corpus | Method | Hit@1 | Hit@5 | MRR@5 |
|---|---|---:|---:|---:|
| 40 | BM25 | 93% | 98% | .953 |
| 40 | BGE | 89% | 98% | .929 |
| 40 | Hybrid | 96% | 99% | .970 |
| 400 | BM25 | 93% | 97% | .950 |
| 400 | BGE | 88% | 97% | .921 |
| 400 | Hybrid | 95% | 99% | .960 |

On 400 records the earlier Hybrid Hit@5 was 88%. The updated pipeline enriches index text and queries with bilingual terms and abbreviations, then adjusts RRF scores by title and keyword topic overlap. Source abstracts remain unchanged. The 400-record set comprises 40 teaching entries and 360 literature abstracts. The 31 historical cases reside in a separate file. Individual runs retrieve only a subset.

For 10 English queries targeting Chinese teaching IDs, Hybrid hit 9 at rank 1 and all 10 by rank 5. For 10 Chinese topic queries targeting English titles, Hybrid hit 5 at rank 1 and all 10 by rank 5. The English probes were visible during glossary construction. Reverse labels come from the same glossary as the retriever and are weak diagnostic labels. Neither set establishes unseen semantic accuracy. On 25 difficult questions, Hybrid Hit@1 was 88% and Hit@5 was 96%.

Run `python scripts/benchmark_enriched.py` to regenerate `eval/output/enrichment/*.json`. It uses the local BGE model by default. Set `RT_EMBED_MODEL` to a compatible SentenceTransformer ID for a separate experiment. Changing the model, corpus or glossary invalidates the vector index.
