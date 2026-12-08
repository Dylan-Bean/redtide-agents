"""Failure attribution: map every failed task to the first concrete cause.

Buckets (checked in priority order):
  tool_error        a tool execution returned an error
  tool_not_called   a required tool was never called
  no_report         no report was produced
  citation_missing  citations absent or not in the corpus/case registry
  case_missing      a real-event task produced no [CASE###] citation
  modality_ignored  image/time-series evidence was supplied but not cited
  retrieval_miss    no knowledge-base search result reached the agents
  evidence_underused evidence was retrieved but key points were not covered
  pass              passed
"""
from __future__ import annotations

import json


def attribute_task(task: dict, judge_res: dict, trace=None) -> dict:
    events = list(trace.events) if trace else []
    if any("error" in json.dumps(e.get("result", "")).lower()
           for e in events if e.get("action") == "tool_result"):
        return {"category": "tool_error"}
    if not judge_res.get("tool_ok", True):
        return {"category": "tool_not_called"}
    report = judge_res.get("_report", "")
    if not report:
        return {"category": "no_report"}
    if task.get("must_cite") and not judge_res.get("cite_ok", False):
        return {"category": "citation_missing"}
    if task.get("needs_case") and not judge_res.get("case_ok", False):
        return {"category": "case_missing"}
    if not judge_res.get("modality_ok", True):
        return {"category": "modality_ignored"}
    kb_results = [e for e in events if e.get("action") == "tool_result"
                  and e.get("tool") == "kb_search"]
    if not kb_results and not task.get("needs_case"):
        return {"category": "retrieval_miss"}
    if judge_res.get("passed"):
        return {"category": "pass"}
    return {"category": "evidence_underused"}
