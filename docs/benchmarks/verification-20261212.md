# RedTide verification record · 2026-12-12

PR [#6](https://github.com/Dylan-Bean/redtide-agents/pull/6), branch `fix/domain-reasoning`. Baseline `caf46c0`. No production deployment.

## Retrieval (#4)

[Job and raw top-5 IDs](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48917360033/artifacts/16592445106) · [log](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48917360033/job/150447595184)

40 teaching records vs [400 candidate records](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48835395530/artifacts/16551696790) including the seed set. SHA256 of the two JSONL inputs, in order:

```
a1580fc17e39558716509bbf775fa82e170de310c42d5174315547389e5c5f69
e19032fea5d44607a7139bdad2a363db5241fb8d27d9abeb6942f239828c662a
```

100 shared questions (40 titles, 25 paraphrases, 25 difficult, 10 English probes). Gold IDs refer to the original knowledge base. One hit means any gold ID appeared. The evaluator calls this recall. For multi-gold questions it is Hit@k. MRR@5 uses the first gold rank, zero on a miss.

| Records | Retrieval | Hit@1 | Hit@5 | MRR@5 | Hard Hit@1 | English Hit@1 |
|---:|---|---:|---:|---:|---:|---:|
|40|BM25|85%|92%|.874|76%|20%|
|40|Vector|81%|90%|.844|72%|10%|
|40|Hybrid|87%|95%|.900|80%|30%|
|400|BM25|82%|87%|.843|72%|0%|
|400|Vector|80%|87%|.829|72%|0%|
|400|Hybrid|84%|88%|.856|80%|0%|

CPU sentence-transformers 6.3.0, BAAI/bge-small-zh-v1.5, normalized embeddings, query prefix and NumPy inner product. Hybrid fused up to 20 candidates per ranking with RRF. No lexical substitution on embedding errors. Run Validate PR 6 via workflow_dispatch where available, or trigger the validation paths with [retrieval] in the commit message. The exact commands are in [.github/workflows/validate.yml](../../.github/workflows/validate.yml). The job downloads the specified artifact, appends eval/english.jsonl to a fresh checkout of eval/retrieval_queries.jsonl, and sets KB_CORPUS separately for each input.

The reference labels do not cover equally relevant new papers. The 400-record result measures retention of known IDs under competition. Review top-ranked English sources and add blinded relevance judgments before promoting the candidate. These numbers do not measure generated answers, claim entailment or field accuracy.

## Routing and interpretation (#2, #3)

Run from the repo root with LLM_PROVIDER=mock and RETRIEVAL_MODE=bm25 for smoke checks.

```sh
python -m unittest discover -s tests -v
python scripts/07_multi_agent_demo.py '为什么暴雨后一周内容易发生赤潮？请给出机制链条。'
python scripts/07_multi_agent_demo.py '今天深圳湾水变红，只有目击描述，能确认是有毒赤潮吗？'
python scripts/14_mcp_smoke.py
python scripts/11_replay_monitoring.py --threshold 5
python scripts/15_validate_synthetic.py --weights models/algae_yolo11n.pt
```

- Windows tests 38/38. Streamlit AppTest and CLI in auto mode selected direct/general/not_run (6 CLI trace events). The unverified sighting changed from multi/event/passed to multi/event/insufficient (30 CLI events). The current guard is conservative for text-only events, including historical questions. An attached image or series is not sufficient by itself to establish toxicity. Audit is a workflow state.
- The ecological node was separately exercised by injecting malformed JSON. One repair recovered a valid summary. Repeated invalid output produced a labeled fallback. No live reproduction of the original model output.
- Codex skills/list in an isolated client home discovered redtide as enabled. This checks manifest discovery only.
- Historical SCCOOS replay emitted 105 records and 22 illustrative threshold triggers. Availability times unknown, no forecast eligibility.
- Ultralytics 8.4.232, CPU, seed 20261212, 40 generated images, 725 synthetic targets. Weights SHA256 50846216edc69a2eaf18e9f4a2d4569d8db226cd066e5c51ff93b0d5ca6f8dc5. Precision .637, recall .827, mAP50 .843, mAP50–95 .552. Same generator family as training, no validation on field imagery.

## Live comparison

Unset LLM_PROVIDER=mock before running. Use an authorized env file outside the checkout, and set RETRIEVAL_MODE=bm25 for the same comparison.

```sh
python eval/live_compare.py --env-file /path/to/authorized/.env
```

Four frozen questions, rotating order of Bare, Direct RAG and forced Multi, temperature 0 for default calls. Raw output goes to eval/output/live/<run>/responses.jsonl with references to traces/*.jsonl. Compare claim support manually against sources, unsupported site-specific assertions and uncertainty handling. Citation ID validity alone is insufficient.

deepseek/deepseek-chat connection timed out twice (100.191 s and 100.255 s including retries). The initial development run also had a direct helper signature mismatch, fixed before the second run. The final run stopped on the first transport failure. Zero scored responses in all arms. No live quality, relative latency, fallback rate or cost claims.

## Container and MCP (#5)

[Clean run at 4b6dce8](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48918073583/job/150450004280) · [Chrome screenshots and JSONL traces](https://github.com/Dylan-Bean/redtide-agents/actions/runs/48918073583/artifacts/16592266042)

The initial container health request raced startup. A bounded retry fixed it. MCP 2.x no longer provided the imported FastMCP class, and a local MCP 1.19 installation with Pydantic 2.14 failed to import. Requirements now constrain both packages. In the clean container the external stdio SDK discovered six tools and called reason_about_hab twice. Chrome measured the SVG text bounds (no overflow flagged) and submitted both Streamlit examples. This used offline mock inference. A separate stub-only contract test exercised the comparison harness on all 12 combinations. It is excluded from live results.

```sh
docker build -t redtide-test .
docker run -d --name rt -p 127.0.0.1:8501:8501 redtide-test
# Wait for /_stcore/health to return ok, then run:
docker exec rt python scripts/14_mcp_smoke.py
# Host needs Chrome and the playwright Python package.
python scripts/13_browser_smoke.py
```
