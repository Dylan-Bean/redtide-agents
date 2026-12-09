# LEARNING.md — understand every line in five days (~2–3 h/day)

> Commands use `py`, the Windows Python launcher; on macOS/Linux use `python3`.
>
> Role prompts, the corpus and the eval task set are in **Chinese on purpose** —
> the retrieval model (BGE-zh) and the demo domain are Chinese. Translate them
> freely when you swap in your own domain; everything else is English.

Goal: after this path you can explain why every line of this project exists.
Each day ends with self-check questions — if you can't answer one, re-read the
file it points to; that is where the key insight lives.

---

## Day 1 — The LLM API & the essence of an agent

**Run**: `py scripts/01_hello_glm.py` → `py scripts/02_agent_loop.py`
**Read**: `redtide/llm.py` (≤30 min; focus on how three providers normalize to one interface)

| Concept | Where to see it |
|---|---|
| Message roles: system / user / assistant / tool | script 01 |
| Tokens = the unit of billing and context length | prompt/completion tokens in script 01 output |
| Temperature: 0 = stable, 1 = creative; evaluations use low temperature | llm.py / config.py |
| **An agent = a while loop + function calling.** Nothing more magical | script 02 |
| Why a tool error must feed back to the model instead of crashing | tools.py try/except vs. script 02 |

**Self-check**:
1. What three things does a model-returned tool call contain? (id / name / arguments)
2. Why feed a tool result back as a `role=tool` message instead of appending it to the user message?
3. What happens if you set `MAX_STEPS` to 1 in script 02?

## Day 2 — RAG (retrieval-augmented generation)

**Run**: `py scripts/03_build_kb.py` (first run downloads the BGE model; watch what each self-test query retrieves) → `py eval/retrieval_eval.py`
**Read**: `redtide/embeddings.py` → `redtide/kb.py` → `redtide/retrieval.py` → skim 5 entries of `knowledge/corpus.jsonl`

| Concept | Where to see it |
|---|---|
| Embedding = text → vector; semantically close = vector close | script 03 retrieval output |
| Queries and documents must share one embedding model; BGE wants a query-side instruction prefix | embeddings.py header |
| L2-normalized vectors: inner product = cosine similarity | embeddings.py |
| The embedding cache keeps repeated evaluation runs cheap | embeddings.py `_cache` |
| Index invalidation: rebuild whenever the model or corpus changes, or old and new vectors silently mix | kb.py `meta.json` |
| Hybrid retrieval: BM25 keeps exact terms; RRF fuses two rankings without score calibration | retrieval.py, kb.py `search` |
| Evaluating retrieval separately from generation | eval/retrieval_eval.py |

**Self-check**:
1. What are the risks of raising vs. lowering `top_k`? (context noise vs. missing evidence)
2. How is the text chunked here, and why is "one entry = one chunk" acceptable?
3. Why must switching to embedding-3 force an index rebuild?

## Day 3 — Multi-agent orchestration (LangGraph)

**Run**: the Streamlit UI (`streamlit run app/streamlit_app.py`), ask an example question (examples 4 and 5 load the sample image and series), expand the trajectory, and open the matching JSONL in `traces/`.
**Read**: `redtide/multi_agent.py` (state → supervisor → experts → audit → report)

| Concept | Where to see it |
|---|---|
| State: explicit data passed between nodes, with reducers for parallel writes | `MAState` + `_merge_*` in multi_agent.py |
| A domain agent = role prompt + its own tool set + output schema | `ROLE_PROMPTS` / `_ask_expert` |
| **Parallel fan-out**: physical and ecological run as separate tasks in one superstep | `supervisor` sets `next_agents`; `_route` returns `Send(...)` |
| Why reducers are required: two parallel experts both write `agent_notes` / `evidence` | `_merge_notes`, `_merge_evidence` |
| The audit send-back is a conditional edge, not the model being "well-behaved" | `audit` sets `revisit`; supervisor routes it |
| Loop bound: max two rounds, then the audit is forced ready | `can_return` in `audit` |
| Output parsing tolerance: code fences, chatty preamble | `parsing.py::extract_json` |
| Trajectories: one JSONL per run, the foundation of every analysis | trace.py |

**Self-check**:
1. After `Send` fans out to two experts, why does `supervisor` run only once rather than once per expert?
2. What would happen to `agent_notes` if you removed the reducer and both experts returned a dict?
3. How would you add a human-approval step before the report node?
4. Why is the supervisor deterministic, and where does model autonomy actually live?

## Day 4 — MCP: USB for tools

**Run**: `py scripts/04_test_mcp.py` (speak the protocol by hand) → merge the repo-root `.mcp.json` into your own project (Windows: `command` `python` → `py`), restart Claude Code, and see the five tools appear.
**Read**: `mcp/redtide_mcp_server.py`

| Concept | Where to see it |
|---|---|
| MCP = JSON-RPC 2.0 over stdio: initialize → tools/list → tools/call | script 04 output |
| The `@mcp.tool()` decorator: the docstring is the tool description the model reads | mcp server |
| One tool set, two consumers: in-process calls + external MCP clients | `make_executor` reuse in tools.py |

**Self-check**:
1. MCP vs. plain function calling? (protocol, cross-client reuse, process isolation)
2. Why does `tools/list` return descriptions too? (a new consumer still needs the prompt)

**A real pitfall from this repo (a good debugging story)**:
The first `tools/call` deadlocked in the MCP server. Root cause: the embedder
initialized its CUDA context on an anyio worker thread, which hangs on
Windows + torch 2.x. Fix: warm up one embedding call on the main thread at
server start (see the comment in `mcp/redtide_mcp_server.py`). Debugging path:
initialize/tools/list answered instantly while only tools/call hung → isolate
the inference step → minimal reproduction + one-variable-at-a-time experiments
→ thread/CUDA initialization ordering.

## Day 5 — Evaluation & failure attribution

**Run**:
```bash
py eval/retrieval_eval.py                       # dense vs BM25 vs hybrid
py eval/run_eval.py --suite core --limit 5 --workers 2 --tag smoke
py eval/run_eval.py --suite all --workers 4     # full 90-task benchmark
py eval/report.py --tag benchmark_v1 full_v1 adv_v1   # merge batches into one summary
```
**Read**: `eval/judge.py` → `eval/attribute.py` → `eval/run_eval.py`

| Concept | Where to see it |
|---|---|
| Task design: synonym groups + required tool/modality evidence, rule-based and reproducible | `eval/tasks/*.jsonl` |
| Six suites: core / threshold / multimodal / timeseries / real_cases / adversarial | `eval/tasks/` |
| Retrieval metrics: Recall@1/3/5 and MRR, reported per difficulty group | `eval/retrieval_eval.py` |
| **Failure attribution buckets**: locate before you optimize, never blind-tune prompts | attribute.py |
| Parallel evaluation: thread pool, incremental JSONL, per-task trajectory | run_eval.py |
| The config a batch ran under is stored next to its scores | run_eval.py `run_config`, summary.py |
| Local-only results: the harness is the deliverable, not a frozen number | `eval/output/` is git-ignored |

**Self-check**:
1. Why must the threshold task call `check_warning_threshold` instead of trusting the report's arithmetic?
2. What is the difference between `evidence_underused` and `retrieval_miss`, and how do you fix each?
3. Why do the real-case tasks require a `[CASE###]` citation as well as a `case_search` call?
4. What does mock mode prove, and what does it not prove?

---

## Day 6 — Multimodal evidence: image + time series

**Run**:
```bash
py scripts/07_multi_agent_demo.py "这张显微图里藻细胞密度如何？" --image assets/samples/val_000.jpg
py scripts/07_multi_agent_demo.py "叶绿素峰值和趋势如何？" --series data/real/sccoos_scripps_2023_2024.csv --column Avg_Chloro
py scripts/08_real_demo.py
```

| Concept | Where to see it |
|---|---|
| Image observation: YOLO detector or OpenCV blob fallback, quality + uncertainty | `redtide/vision.py` |
| Time-series observation: peak / Kendall trend / changepoint / monthly means | `redtide/series.py` |
| How observations enter the graph and become `[IMG1]` / `[TS1]` citations | `multi_agent.py::_ask_expert` / `report` |
| A length cap must not cut off the fields at the end of an observation | `multi_agent.py::_image_view` |
| Measured columns and peak-day values: name what the file counted, call the rest unknown | `series.py` `columns` / `peak_day_values` |
| Deterministic numbers travel to the report as facts to quote | `multi_agent.py::_tool_facts` |
| Deterministic numeric tools instead of model arithmetic | `tools.py::analyze_timeseries` |
| Real events from official bulletins, cited as `[CASE###]` | `knowledge/cases.jsonl`, `cases.py` |
| Cross-modal consistency check | `multi_agent.py::audit` prompt |
| Teaching detector training on synthetic images | `scripts/06_train_algae_yolo.py` |

**Self-check**:
1. Why does the supervisor keep a deterministic policy even when an LLM is configured?
2. What stops the audit → expert → audit loop from running forever?
3. Why report density per 100k pixels instead of cells/L when no scale metadata exists?
4. Why can a single microscopy frame not separate in-situ growth from physical accumulation?
5. How do the annual-summary records differ from the event records in `cases.jsonl`?
