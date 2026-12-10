# Red Tide Multi-Agent Reasoning 🌊

A complete, runnable multi-agent system for harmful-algal-bloom (red tide)
mechanism reasoning. A deterministic supervisor coordinates **six LLM agents**
— hypothesis, three tool-using domain experts, evidence audit and report
writer — evidence flows through **three channels** — a curated knowledge base,
documented real events, and measured multimodal data (microscopy images +
monitoring time series) — and every claim in the final report must carry a
citation.

**LangGraph · function calling · hybrid RAG · YOLO · real bulletins · evaluation & failure attribution**

## Getting started

- [Local usage and deployment guide](docs/usage.md)
- [Evaluation protocol and evidence status](docs/benchmark_protocol.md)
- No LLM key required for the explicitly labelled mock/BM25 workflow. Mock scores are **not** real-model quality or latency claims.

## Architecture

```mermaid
flowchart TB
    Q[Question + optional image / CSV] --> H[Hypothesis Agent<br/>2-3 competing hypotheses]
    H --> S{{Supervisor<br/>deterministic, auditable routing}}
    S -->|parallel fan-out| P[① Physical Dynamics Agent<br/>tide / front / mixing / retention]
    S -->|parallel fan-out| E[② Ecological State Agent<br/>species / phase / image + series]
    P --> S
    E --> S
    S --> C[③ Causal Reasoning Agent<br/>cause→effect edges / confounders]
    C --> S
    S --> A[④ Evidence Audit Agent<br/>per-hypothesis verdicts<br/>cross-agent consistency]
    A -->|insufficient: send one expert back| S
    A -->|ready| R[Report Writer<br/>KB / CASE / IMG / TS citations]
    K[(Knowledge base<br/>40 mechanism entries)] -.-> P & E & C
    X[(Real events<br/>31 bulletin records)] -.-> E & C
    I[[YOLO / OpenCV<br/>image observation]] -.-> E
    T[[Deterministic series tool<br/>peak / trend / changepoint]] -.-> E
    J[Trajectory JSONL] -.-> S & P & E & C & A & R
```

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

1. **Knowledge base** (`knowledge/corpus.jsonl`, 40 Chinese mechanism entries).
   Hybrid retrieval fuses dense BGE-zh embeddings with BM25 using Reciprocal
   Rank Fusion; `RETRIEVAL_MODE=hybrid|vector|bm25` selects the mode.
2. **Documented events** (`knowledge/cases.jsonl`, 31 records built from the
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
假设生成 → 动力分析 ∥ 生态识别 → 因果推理 → 证据审计（可打回）→ 报告。每条结论
必须带 `[KB###]` / `[CASE###]` / `[IMG1]` / `[TS1]` 引用；知识库、真实公报事件、
图像与时序数据三条证据通道在共享状态中汇合。

```bash
python scripts/03_build_kb.py
python scripts/08_real_demo.py
streamlit run app/streamlit_app.py
```

内置 40 条中文机制语料、31 条 2021–2023 年《中国海洋灾害公报》真实事件、一份
SCCOOS/CalHABMAP 公开周监测序列，以及 90 题评测 + 90 条检索查询的本地评测框架。
评测输出写在 `eval/output/`，不入库。
