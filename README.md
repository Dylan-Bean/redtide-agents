# RedTide · Marine ecosystem assistant

The semantic Router selects everyday conversation, Direct RAG or a supervised investigation. The LLM supplies the reasoning. The harness prepares evidence, limits retries, records traces and restores interrupted work. The optional [low-rank classifier](docs/lora.md) adapts task selection on a small Qwen model. It leaves the answering model unchanged.

- [Bilingual index and retrieval evaluation](docs/benchmarks/bilingual.md) · [Real microscopy transfer](docs/vision-real.md) · [Sensor gateway](docs/sensors.md)
- [Browser and Docker test](https://github.com/Dylan-Bean/redtide-agents/actions/runs/49000557531) · [Ready bundles](https://github.com/Dylan-Bean/redtide-agents/actions/workflows/runtime.yml)

Download **RedTide-ready** from a successful assembly run for the 400-record corpus, rebuilt index, BGE model and experimental microscopy weights. Extract, install `requirements.txt` and launch `python -m streamlit run app/streamlit_app.py`. Provide `DEEPSEEK_API_KEY` through the environment for live answers. The default model is `deepseek-flash`. A source-only checkout uses 40 seed records until setup. Use `python scripts/setup_retrieval.py --model-source hf-mirror` for a fresh index, or select `modelscope` after installing its SDK. The lightweight Docker smoke image uses mock and BM25. Build with `--build-arg WITH_DENSE=1` for dense retrieval and mount the model cache when offline.

## Routing and recovery

- Streamlit selects the route and uses Hybrid for live queries. The application and MCP server share Python implementations. CSV and image attachments are measured before reasoning. Related cases, online literature, news leads and official records are separate evidence types. Only dated and geographically matched AFCD sightings can be considered as online observations. No sighting alone establishes toxicity or causation. Source links and available dates are attached to the run. Public searches use Europe PMC, Bing News, [AFCD](https://data.gov.hk/en-data/dataset/hk-afcd-afcdlist-red-tide-location) and optionally Brave with `BRAVE_SEARCH_API_KEY`.
- Use a stable checkpoint ID to opt in to local SQLite graph persistence. To resume an interrupted command, repeat it with the same inputs and add `--resume`. Retrieval and batch evaluators also support resuming. A node interrupted during a remote call can repeat that call.
- The [manual live evaluation](.github/workflows/live.yml) needs the Actions secret `DEEPSEEK_API_KEY` and main branch. It runs 4 fixed prompts × 3 arms without web augmentation. Compare evidence, missing information and unsupported claims manually against the sources. Raw outputs are saved under `eval/output/live`. Local alternative: `python eval/live_compare.py --model deepseek-flash --require-expanded` in the prepared environment.

```sh
python scripts/07_multi_agent_demo.py "今天深圳湾变红，能确认赤潮吗？" --checkpoint-id bay-demo
python eval/run_eval.py --tag hab90 --workers 1
python eval/retrieval_eval.py --modes bm25 --resume
```

## Getting started

- [Portable agent skill](skills/redtide/SKILL.md)
- [Domain reasoning and data expansion](docs/domain_reasoning.md)
- [400-record candidate corpus ingestion run](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48835395530)

- [Local usage and deployment guide](docs/usage.md)
- [Evaluation protocol and evidence status](docs/benchmark_protocol.md)
- No LLM key required for the explicitly labelled mock/BM25 workflow. Mock scores are **not** real-model quality or latency claims.

## Architecture

<p align="center">
  <img src="docs/architecture.svg" width="600" alt="RedTide architecture: the router sends general questions to Direct, and event, observation and forecast tasks to the supervised graph.">
</p>

[Open the full-size diagram](docs/architecture.svg)

General text-only questions can use a direct evidence-assisted LLM path (auto workflow); event, observation and forecast tasks use the full graph. The diagram shows logical order. Each expert and the audit node return control to the Supervisor. It merges results, schedules the next step and permits at most one targeted retry. An insufficient audit produces a provisional report with evidence gaps. Tools and trace logging are cross-cutting services.

The supervisor uses deterministic routing for a given graph state; LLM audit decisions can vary between runs. The trajectory records the actual route. The first evidence round runs
`physical` and `ecological` **concurrently** as separate LangGraph tasks
(`Send` fan-out with state reducers); `causal` then synthesises both; `audit`
may send one named expert back for a second round (max two), after which the
graph re-audits and writes the report.

### What each piece demonstrates

| Capability | Where it lives |
|---|---|
| LangGraph orchestration, parallel fan-out, conditional send-back | `redtide/multi_agent.py` |
| Function calling (5 tools, per-role tool sets) | `redtide/tools.py`, `redtide/loop.py` |
| Hybrid RAG (FAISS + BM25 + reciprocal-rank fusion) | `redtide/kb.py`, `redtide/retrieval.py` |
| Multimodal evidence: image + numeric time series | `redtide/vision.py`, `redtide/series.py` |
| Structured real-event retrieval | `redtide/cases.py`, `knowledge/cases.jsonl` |
| Evaluation, failure attribution, retrieval metrics | `eval/` |
| Streamlit UI: image / CSV upload, one-click sample evidence | `app/streamlit_app.py` |
| MCP server exposing the same tools | `mcp/redtide_mcp_server.py` |

## Quick start

```bash
# 1. Dependencies (Python 3.10+; 3.12 recommended)
python -m pip install -r requirements.txt

# 2. Configure: copy .env.example to .env and fill in one key
#    DEEPSEEK_API_KEY=...        (OpenAI-compatible, function calling)
#    ZHIPUAI_API_KEY=...
#    ANTHROPIC_AUTH_TOKEN=...    (any Anthropic-compatible gateway)
#    No key? Everything still runs in offline mock mode.
cp .env.example .env

# 3. Build the FAISS index from the corpus
python scripts/03_build_kb.py

# 4. Ask a question (report + trajectory land on disk)
python scripts/07_multi_agent_demo.py "为什么暴雨后一周内容易发生赤潮？"
python scripts/07_multi_agent_demo.py "这张显微图里藻细胞密度如何？" --image assets/samples/val_000.jpg
python scripts/07_multi_agent_demo.py "叶绿素峰值和趋势如何？" --series data/real/sccoos_scripps_2023_2024.csv --column Avg_Chloro

# 5. Full multimodal + real-case demo
python scripts/08_real_demo.py

# 6. Browser UI — examples 4 and 5 load the sample image / sample series
streamlit run app/streamlit_app.py
```

Windows: use `py -3.12` if `python` is not on PATH, and `copy` instead of `cp`.

The UI calls the model with the key in your `.env`. To keep it reachable from
this machine only, start it with `--server.address 127.0.0.1`.

## Evidence channels

1. **Knowledge base** (`knowledge/corpus.jsonl`, 40 Chinese mechanism entries, plus 360 linked open-access abstracts in the expanded bundle).
   Hybrid retrieval fuses dense BGE-zh embeddings with BM25 using Reciprocal
   Rank Fusion; `RETRIEVAL_MODE=hybrid|vector|bm25` selects the mode.
2. **Documented events** (`knowledge/cases.jsonl`, 28 events and 3 annual summaries built from the
   official *China Marine Disaster Bulletin* 2021–2023 by
   `scripts/09_build_cases.py`). Each event keeps date, sea area, province,
   species, area, loss and source. Reports cite them as `[CASE2023-01]`.
3. **Measured multimodal data**:
   - images: a YOLO11n detector (`models/algae_yolo11n.pt`) trained on synthetic
     microscopy-like images, with an OpenCV blob-counting fallback; the
     structured observation (count, density, coverage, quality, uncertainty)
     enters the shared state and is cited as `[IMG1]`.
   - time series: a deterministic analyser returns peak, trend (Kendall τ),
     single changepoint, monthly means and threshold exceedance, together with
     the columns the file actually measured and their values on the peak day;
     cited as `[TS1]`. A real weekly SCCOOS/CalHABMAP sample ships in `data/real/`.

The report prompt requires the matching citation for every channel used. Run-scoped citation provenance checks flag citations not retrieved or observed in that execution. Lexical review candidates are not semantic entailment. Failed/exhausted audit is explicitly marked provisional, and
the audit agent checks cross-agent and cross-modal consistency instead of
letting a single agent's narrative stand. Numbers that code computed — a
threshold, a peak, an image-quality verdict — reach the report writer as facts
to quote; groups the data never measured are reported as unknown, not guessed.

## Tools (function calling)

| Tool | What it does |
|---|---|
| `kb_search` | hybrid knowledge-base search |
| `kb_stats` | corpus size and category distribution |
| `check_warning_threshold` | species threshold vs measured cells/L (deterministic) |
| `analyze_timeseries` | peak / trend / changepoint / exceedance from a CSV |
| `case_search` | real events by keyword, year, sea area or species |

Tools never raise: errors are returned as JSON and fed back to the model, so an
agent can retry or change strategy. Each expert gets only the tools relevant to
its role, and `RETRIEVAL_TOP_K` sets how many entries one `kb_search` returns.

## Evaluation

### Verified retrieval baseline

On 90 labeled queries (40 title, 25 paraphrase, 25 hard), BM25-only retrieval achieved Recall@1 **92.2%**, Recall@3 **96.7%**, Recall@5 **97.8%**, MRR@5 **0.944**; hard-subset Recall@1 **76.0%**. These are measured results from [CI run 48326757777](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48326757777), revision `2bf83ed`, not real-model end-to-end accuracy. See [benchmark details](docs/benchmarks/bm25.md).

The benchmark has **90 tasks in six suites** plus a **90-query retrieval set**:

| Suite | Tasks | Focus |
|---|---|---|
| `core` | 30 | mechanism, species, monitoring, treatment, early warning |
| `threshold` | 10 | deterministic threshold tool and response level |
| `multimodal` | 10 | image evidence + single-frame limitations |
| `timeseries` | 10 | real SCCOOS data: peak, trend, changepoint, caveats |
| `real_cases` | 20 | exact facts from the 2021–2023 bulletins |
| `adversarial` | 10 | false premises, spatial mismatch, over-extrapolation, missing data |

```bash
python eval/retrieval_eval.py                 # dense vs BM25 vs hybrid
python eval/run_eval.py --suite all --workers 4
python eval/run_eval.py --suite core --limit 3 --workers 2 --tag smoke
python eval/report.py --tag benchmark_v1 full_v1 adv_v1   # merge batches
```

Every task records score, pass flag, required-tool use, citations, rounds,
tokens, latency and a full trajectory, and `summary.json` keeps the config the
batch ran under (provider, model, retrieval mode, `top_k`, audit send-back).
Failures are attributed to
`tool_error / tool_not_called / no_report / citation_missing / case_missing /
modality_ignored / retrieval_miss / evidence_underused` — attribute first, then
fix code or prompts. Results are written to `eval/output/` and are
**deliberately git-ignored** to avoid publishing private inputs. Publish selected sanitized benchmark artifacts with commit/model/config metadata. See the [evaluation protocol](docs/benchmark_protocol.md).

## Directory

```
redtide/            core package: config / llm / embeddings / kb / retrieval / tools /
                    cases / series / vision / multi_agent / parsing / trace / svg_art
scripts/            teaching + demo scripts (API → agent loop → RAG → MCP → YOLO → demo → cases)
mcp/                MCP server (stdio) exposing the same tools
app/                Streamlit UI (multi-agent, image / CSV upload, sample evidence)
eval/               task suites / judge / attribution / retrieval metrics / runner / merge
knowledge/          corpus.jsonl + cases.jsonl + auto-built FAISS index
models/             algae_yolo11n.pt (teaching detector; rebuild with script 06)
assets/samples/     eight synthetic microscopy images used by the multimodal suite
data/real/          public SCCOOS/CalHABMAP weekly sample series
tests/              unit tests: graph routing / tools / retrieval / vision / SVG sanitizer
LEARNING.md         a guided path through every module
```

## Design notes

- **Why a graph instead of one prompt**: each role has its own prompt, tools and
  output schema; parallel fan-out cuts wall time; conditional edges make the
  audit send-back explicit; shared state plus JSONL trajectories make failure
  attribution possible.
- **Why a deterministic supervisor**: routing is part of the experiment. A
  rule-based policy is reproducible and auditable; the LLM's autonomy lives in
  the expert and audit nodes, where it is actually needed.
- **Why hybrid retrieval**: dense vectors handle paraphrase; BM25 keeps exact
  species names and numeric standards; RRF needs no score calibration. The
  retrieval eval reports hard-query Recall@1 and MRR separately.
- **Why deterministic numeric tools**: the model should not do arithmetic.
  Threshold checks and time-series statistics come from code, are cited, and
  are scored exactly in evaluation.
- **Multimodal honesty**: a single microscopy frame cannot separate in-situ
  growth from physical accumulation, and a single station cannot establish
  causation. The audit prompt and the report's data-gap section must say so.

## Reliability and context management

- Runtime tool allowlist: only the current role's declared tools execute.
- Evidence provenance checks the citations against the evidence supplied to that run, not just the global corpus. Optional model-based claim review reports supported, contradicted, or insufficient evidence; it is not a guarantee of scientific validity.
- Bounded structured context packs preserve complete JSON values; omitted items are counted. Local opt-in session memory records user questions, bounded report excerpts and provenance metadata; prior reports are untrusted context, not new evidence.
- Offline CI uses mock inference and BM25. Real inference, hybrid retrieval and synthetic detector scores must be evaluated separately.

## Boundary

This is a research/teaching system. Domain conclusions are illustrative and do
not replace monitoring, regulation or scientific advice. The built-in corpus
and case records are public-domain teaching material; the sample time series is
public SCCOOS/CalHABMAP data (see `data/real/README.md`).

## License

MIT — see [LICENSE](LICENSE).

## 中文简介

以"赤潮机制推演"为场景的完整多智能体系统：**6 个 Agent + 规则 Supervisor**——
假设生成 → 动力分析 ∥ 生态识别 → 因果推理 → 证据审计（可打回）→ 报告。通用问题可直接回答。对具体事件区分观测、来源、假说与证据缺口。知识库、真实公报事件、
图像与时序数据三条证据通道在共享状态中汇合。

```bash
python scripts/03_build_kb.py
python scripts/08_real_demo.py
streamlit run app/streamlit_app.py
```

内置 40 条中文机制语料、28 条真实事件、3 份 2021–2023 年《中国海洋灾害公报》年度汇总、一份
SCCOOS/CalHABMAP 公开周监测序列，以及 90 题评测 + 90 条检索查询的本地评测框架。
评测输出写在 `eval/output/`，不入库。
