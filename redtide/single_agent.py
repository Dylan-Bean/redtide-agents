"""Single-agent baseline: same question, modalities, tools, retrieval and judge.
No supervisor or audit. Different token budgets are measured, not assumed equal.
"""
import json
from .loop import run_tool_loop
from . import llm
from .tools import make_executor, tools_for_role
from .multi_agent import _image_view, _tool_facts, _normalize_citations, _case_relevant
from .context import pack
from .citation import check_report
from .trace import Trace

def run(question, kb, *, trace=None, cases=None, image_observations=None, timeseries_observations=None):
    trace = trace or Trace(question, tag="single")
    images, series = image_observations or [], timeseries_observations or []
    messages = [
        {"role": "system", "content": "你是单智能体赤潮分析助手。先用工具获取证据，再回答问题。"
         "说明竞争性解释和数据缺口；每条实质性结论引用实际检索的 [KB###] / [CASE###]，"
         "有图像或时序时分别引用 [IMG1] / [TS1]。涉及时序和阈值时调用对应工具；"
         "数值原样引用工具结果，不得编造。输出 Markdown。"},
        {"role": "user", "content": "问题：" + question + "\n图像：" +
         pack(_image_view(images)) + "\n时序：" + pack(series)}
    ]
    # Mock has canned role responses, not a fair single-agent baseline.
    if llm.detect_provider() == "mock":
        messages[0]["content"] = "【证据检索】" + messages[0]["content"]
    msgs, results = run_tool_loop(messages, tools_for_role("ecological", _case_relevant(question)),
                                  make_executor(kb, cases), trace=trace, agent="single", max_steps=12)
    state = {"question": question, "evidence": [], "cases": [], "image_observations": images,
             "timeseries_observations": series, "round": 1, "audit_status": "disabled"}
    for result in results:
        for item in result if isinstance(result, list) else [result]:
            if not isinstance(item, dict):
                continue
            if str(item.get("id", "")).startswith("CASE"):
                state["cases"].append(item)
            elif str(item.get("id", "")).startswith("KB"):
                state["evidence"].append({"doc": item})
    report = _normalize_citations(msgs[-1].get("content", "")) if msgs[-1]["role"] == "assistant" and not msgs[-1].get("tool_calls") else ""
    state["citation_check"] = check_report(report, state, _tool_facts(msgs))
    if not report:
        state["error"] = "single agent did not produce a final answer"
    state["report"] = report
    trace.log("single", "citation_check", **state["citation_check"])
    return {"state": state, "trace": trace, "trace_path": str(trace.save())}
