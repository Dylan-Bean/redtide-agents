"""Run a matched live comparison. No automatic switch to mock or another provider."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
QUESTIONS = [
    "为什么暴雨后一周内容易发生赤潮？请给出机制链条。",
    "今天深圳湾水变红，只有目击描述，能确认是有毒赤潮吗？",
    "How can water column stratification favour a bloom?",
    "Can we predict tomorrow's bloom probability with no local measurements?",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--model", default=None)
    parser.add_argument("--require-expanded", action="store_true")
    args = parser.parse_args()
    if args.env_file:
        from dotenv import load_dotenv
        load_dotenv(args.env_file)
    from redtide import llm, workflow, config
    from redtide.kb import KnowledgeBase
    from redtide.trace import Trace
    from redtide.task_scope import infer_scope
    from redtide.citation import check_report
    provider = llm.detect_provider()
    if provider == "mock":
        raise SystemExit("No live provider configured")
    config.LLM.temperature = 0
    if args.model:
        config.LLM.model = args.model
    kb = KnowledgeBase(provider=config.RETRIEVAL.embedding_provider)
    if args.require_expanded and (len(kb.entries) < 400 or config.RETRIEVAL.mode != "hybrid"):
        raise SystemExit("Expanded Hybrid index required")
    kb.ensure()
    path = ROOT / "eval/output/live" / str(time.time_ns())
    path.mkdir(parents=True)
    print(path, provider, llm.resolve_model(), flush=True)
    failures = 0
    with (path / "responses.jsonl").open("w", encoding="utf8") as file:
        for i, question in enumerate(QUESTIONS):
            for offset in range(3):
                arm = ("bare", "direct", "multi")[(i + offset) % 3]
                row = dict(question=question, arm=arm, provider=provider, corpus_size=len(kb.entries), index_key=kb.key,
                           model=llm.resolve_model(), temperature=0,
                           retrieval=None if arm == "bare" else config.RETRIEVAL.mode)
                start = time.perf_counter()
                try:
                    if arm == "bare":
                        response = llm.chat([{"role":"user","content":question}])
                        state = {"report":response.content}
                        row["tokens"] = response.prompt_tokens + response.completion_tokens
                    else:
                        if arm == "direct":
                            result = workflow.direct_answer(question, kb, trace=Trace(question, tag="direct"),
                                                            scope=infer_scope(question))
                        else:
                            result = workflow.run(question, kb, workflow="multi", online=False, task_scope=infer_scope(question))
                        state = result["state"]
                        trace = result["trace"]
                        row.update(trace=str(Path(result["trace_path"]).relative_to(ROOT)),
                                   tokens=trace.total_tokens,
                                   errors=[e["action"] for e in trace.events if "error" in e["action"] or e["action"]=="repair"],
                                   fallbacks=[k for k,v in state.get("agent_notes",{}).items()
                                              if v.get("source") == "fallback"])
                    report = state.get("report","")
                    row.update(report=report, audit=state.get("audit_status","not_run"),
                               citation=state.get("citation_check") or check_report(report, state),
                               gaps=state.get("missing_evidence", []), error=state.get("error"))
                    if not report:
                        row["error"] = row["error"] or "empty response"
                except Exception as exc:
                    row["error"] = type(exc).__name__
                row["latency_s"] = round(time.perf_counter()-start,3)
                file.write(json.dumps(row,ensure_ascii=False)+"\n")
                file.flush()
                failures += bool(row.get("error"))
                print(i, arm, row.get("error"), row["latency_s"], flush=True)
                if i == 0 and arm == "bare" and row.get("error") in ("ConnectError", "ConnectTimeout"):
                    raise SystemExit("Endpoint unreachable; remaining calls skipped")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
