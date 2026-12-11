# Domain reasoning and evidence expansion

The system supports general mechanism explanations as well as event-specific analysis, observation interpretation and conditional forecast assistance. Scope can be overridden through CLI or MCP. General explanations may use background scientific reasoning; specific observed facts require actual evidence.

## Literature ingestion
Run `python scripts/10_expand_corpus.py --target 400` to create a separate corpus using Europe PMC's REST search and explicit open-license checks. The command exits nonzero if the target is not reached. It does not replace the original benchmark corpus. Set KB_CORPUS to the absolute expanded.jsonl path to use it; rebuild the embedding index. Review topical relevance, article license and quality before redistribution. The importer uses English abstracts; Chinese cross-language retrieval should be separately tested with multilingual embeddings or query translation. The existing 90-query benchmark is not a held-out evaluation of new literature.

Sources:
- https://dev.europepmc.org/RestfulWebService
- https://dev.europepmc.org/downloads/openaccess
- https://coastalscience.noaa.gov/science-areas/habs/hab-monitoring-system/
- https://www.ncei.noaa.gov/products/harmful-algal-blooms-observing-system
- https://sccoos.org/harmful-algal-bloom/
- https://github.com/USEPA/provisional_habs (freshwater, provisional; not marine evidence)

LLM-generated question variants, candidate mechanisms and missing-knowledge prompts are useful retrieval aids, not verified documents or field data. Keep them separate from source-linked evidence.

## Monitoring roadmap

The current software handles uploaded images and historical CSVs. For live sensing, ingest timestamped, georeferenced UAV/remote sensing imagery, sensor measurements and available-at timestamps. Preserve platform metadata and calibrate image-derived quantities. Detect anomalies, then trigger a scoped diagnosis. Evaluate forecast skill against a baseline with and without microbial features, matching sites and sampling/availability times and holding out whole events or sites. Report lead time, error and uncertainty. No operational UAV integration or validated forecast is claimed.

## Hugging Face
Local BGE weights are downloaded from Hugging Face Hub on first use. The anonymous-request warning is informational; an optional read token may help rate limits. Uploading the project is not required. BM25-only mode does not require a model download.

## Skill
Copy skills/redtide into the supported client's skills directory. Configure the MCP server separately using its documented stdio configuration. A skill supplies instructions; it does not itself run the graph or connect live hardware.

## Historical monitoring replay

`python scripts/11_replay_monitoring.py --threshold 20` reads the bundled SCCOOS series in time order and emits JSONL observation/anomaly events. The threshold is a user-selected illustrative trigger, not a validated HAB threshold. The source lacks reliable availability timestamps, so this replay is descriptive only and must not be used to evaluate forecast skill. Real-time integration needs ingestion adapters and actual arrival timestamps.

## Synthetic query expansion

With a configured real LLM, `python scripts/12_generate_queries.py --limit 10` creates a separate draft list of bilingual questions grounded in existing document titles/abstracts. These are retrieval-query candidates, not independent validation labels or facts, and must be reviewed before use. They are intentionally excluded from the evidence corpus.

## Adaptive reasoning
The CLI and Streamlit default to auto workflow selection. General text-only questions use a direct LLM answer with bounded multi-query retrieval; Chinese/English query variants are model-generated retrieval aids. Event-specific questions, uploaded observations and forecast assistance run the full multi-agent graph. Use `--workflow multi` to inspect the complete graph for a general question. The direct path has audit status not_run, not passed. It is not a validated improvement in answer quality until benchmarked.

The open literature ingestion workflow produced 400 candidate records (40 original teaching entries plus 360 source-linked abstracts); see [run and artifact](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48835395530). These records are generated separately from the baseline corpus. Download the artifact or run the importer. Review topic relevance and source licenses before redistribution.
