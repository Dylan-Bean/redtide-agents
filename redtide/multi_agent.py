"""Multi-agent orchestration: a Supervisor routing to four domain experts.

Difference from graph.py (the legacy 4-node pipeline):
  - graph.py: fixed hypothesize -> retrieve -> critique -> report
  - this module: Supervisor decides who works next; each domain expert is an
    independent agent with its own role prompt, tools and output schema:
        physical  动力分析 (潮汐/流场/锋面/混合/滞留)
        ecological 生态识别 (藻种/群落/藻菌互作/图像证据)
        causal    因果推理 (因果边/竞争解释/证据编号)
        audit     证据审计 (逐假设判定 + 跨智能体一致性 + 打回)
    The audit agent can send work back to a named expert (max 2 rounds), then
    the report node synthesises all notes.

The graph is still LangGraph; the difference is the topology (supervisor +
experts + send-back) rather than a fixed pipeline.
"""
from __future__ import annotations

import json
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from . import llm
from .agents import _clip, extract_json, normalize_hypotheses
from .config import ORCHESTRATOR
from .loop import run_tool_loop
from .tools import TOOLS_SCHEMA, make_executor

EXPERTS = ("physical", "ecological", "causal")
EXPERT_CN = {"physical": "动力分析", "ecological": "生态识别",
             "causal": "因果推理", "audit": "证据审计"}


class MAState(TypedDict, total=False):
    question: str
    hypotheses: list[dict]
    evidence: list[dict]
    agent_notes: dict          # expert -> {"summary", "citations", "confidence", ...}
    image_observations: list   # structured output of vision.analyze_image
    critiques: dict
    round: int
    ready: bool
    missing_evidence: list[str]
    revisit: str               # expert named by audit for one more pass
    plan: list[str]
    next_agent: str
    report: str
    error: str


# ---------------------------------------------------------------- helpers

def _merge_evidence(evidence: list[dict], collected: list) -> list[dict]:
    seen = {e["doc"]["id"] for e in evidence}
    for item in collected:
        docs = item if isinstance(item, list) else item.get("docs", []) if isinstance(item, dict) else []
        for d in docs:
            if isinstance(d, dict) and d.get("id") and d["id"] not in seen:
                seen.add(d["id"])
                evidence.append({"doc": d, "query": d.get("query", "")})
    return evidence


def _fallback_note(role: str, question: str) -> dict:
    """Deterministic note for mock mode / unparsable output, so the graph never stalls."""
    templates = {
        "physical": "动力条件：关注潮汐、流场、锋面与滞留区；强混合或强平流可能抑制藻类聚集。",
        "ecological": "生态状态：关注优势藻种、群落组装与藻菌互作；叶绿素与细胞密度是直接指标。",
        "causal": "因果链：水动力/营养盐脉冲 → 藻类生长与聚集 → 赤潮事件；需排除平流输送混杂。",
    }
    return {"summary": templates.get(role, ""), "citations": [],
            "confidence": 0.3, "source": "fallback"}


def _ask_expert(role: str, state: MAState, kb, trace) -> dict:
    """Run one domain expert with tools, return a structured note."""
    question = state["question"]
    hyps = state.get("hypotheses", [])
    prior = state.get("agent_notes", {})
    image_obs = state.get("image_observations", [])

    role_prompts = {
        "physical": (
            "【动力分析智能体】你是物理海洋学专家。围绕问题分析潮汐、流场、锋面、混合、"
            "上升流与滞留时间等动力条件，判断它们对藻类聚集/输运的作用。用 kb_search 检索证据。"
            "只输出 JSON：{\"summary\":\"...\",\"factors\":[\"...\"],\"citations\":[\"KB###\"],"
            "\"causal_claims\":[\"...\"],\"confidence\":0.0-1.0}"
        ),
        "ecological": (
            "【生态识别智能体】你是海洋微生物生态专家。分析优势藻种、群落组成、藻菌互作、"
            "营养盐限制与赤潮相位（起始/维持/衰亡）。若输入含图像观测，必须结合图像证据。"
            "用 kb_search 检索；若有细胞密度数值，可调用 check_warning_threshold。只输出 JSON："
            "{\"summary\":\"...\",\"species\":[\"...\"],\"phase\":\"...\",\"citations\":[\"KB###\"],"
            "\"causal_claims\":[\"...\"],\"confidence\":0.0-1.0}"
        ),
        "causal": (
            "【因果推理智能体】你是因果推断专家。基于前序专家的结论与证据，构建可审计的因果链"
            "（cause→effect，注明证据编号），列出至少一个竞争性解释，并指出混杂因素。"
            "只输出 JSON：{\"summary\":\"...\",\"edges\":[{\"cause\":\"...\",\"effect\":\"...\","
            "\"evidence\":[\"KB###\"],\"confidence\":0.0-1.0}],\"competing\":[\"...\"],"
            "\"confounders\":[\"...\"],\"confidence\":0.0-1.0}"
        ),
    }

    user = [f"问题：{question}",
            "待检验假设：" + json.dumps(hyps, ensure_ascii=False)]
    if prior:
        user.append("前序专家结论：" + json.dumps(
            {k: v.get("summary", "") for k, v in prior.items()}, ensure_ascii=False))
    if image_obs:
        user.append("图像观测（多模态证据）：" + json.dumps(image_obs, ensure_ascii=False)[:1500])

    tools = TOOLS_SCHEMA if role == "ecological" else TOOLS_SCHEMA[:1]
    try:
        msgs, collected = run_tool_loop(
            [{"role": "system", "content": role_prompts[role]},
             {"role": "user", "content": "\n".join(user)}],
            tools, make_executor(kb), trace=trace, agent=role, max_steps=4)
    except Exception as exc:  # API/quota/network: keep the graph alive with a template
        note = _fallback_note(role, question)
        note["error"] = f"{type(exc).__name__}: {exc}"[:300]
        note["agent"] = role
        note["evidence_ids"] = []
        trace.log(role, "error", error=note["error"])
        return note, []

    content = next((m["content"] for m in reversed(msgs)
                    if m["role"] == "assistant" and m.get("content")), "")
    try:
        note = extract_json(content)
        if not isinstance(note, dict):
            raise ValueError("note is not an object")
    except (ValueError, AttributeError):
        note = _fallback_note(role, question)
        note["raw"] = _clip(content, 400)
    note["agent"] = role
    docs: list[dict] = []
    for item in collected:
        if isinstance(item, list):
            docs.extend(d for d in item if isinstance(d, dict) and d.get("id"))
        elif isinstance(item, dict) and item.get("id"):
            docs.append(item)
    note["evidence_ids"] = [d["id"] for d in docs]
    return note, docs


# ---------------------------------------------------------------- graph

def build_graph(kb, trace):
    executor = make_executor(kb)  # noqa: F841  (kept for symmetry / future tools)

    def hypothesize(state: MAState) -> dict:
        sys_p = ("【假设生成】你是赤潮机制推演专家。针对问题提出 2-3 个竞争性假设，"
                 "每个说明支持证据（support_expect）与推翻证据（refute_expect）。只输出 JSON："
                 '{"hypotheses":[{"id":"H1","statement":"...","support_expect":"...","refute_expect":"..."}]}')
        try:
            resp = llm.chat([{"role": "system", "content": sys_p},
                             {"role": "user", "content": f"问题：{state['question']}"}],
                            max_tokens=4096)
            hyps = normalize_hypotheses(extract_json(resp.content))
            if not hyps:
                raise ValueError("empty")
        except Exception:
            hyps = [
                {"id": "H1", "statement": "水动力聚集（锋面/滞留）主导赤潮起始",
                 "support_expect": "滞留时间先于叶绿素上升", "refute_expect": "现场增长率接近实验室上限"},
                {"id": "H2", "statement": "营养盐脉冲（径流/混合）触发藻类增长",
                 "support_expect": "营养盐超前于生物量", "refute_expect": "营养盐充足但无响应"},
                {"id": "H3", "statement": "藻菌互作相位切换调控维持与衰亡",
                 "support_expect": "藻际菌群与功能基因随相位变化", "refute_expect": "菌群随水团更替而非相位"},
            ]
        trace.log("hypothesize", "output", n=len(hyps))
        return {"hypotheses": hyps}

    def supervisor(state: MAState) -> dict:
        """Rule-based scheduler with an LLM override when a real model is configured.

        Keeping the rule fallback means the demo always runs (mock mode, no key)
        and the routing is auditable; the LLM can reorder/skip based on the
        question, but only among valid experts.
        """
        notes = state.get("agent_notes", {})
        revisit = state.get("revisit", "")
        round_no = state.get("round", 1)

        if revisit and revisit in EXPERTS and round_no <= 2:
            trace.log("supervisor", "plan", note=f"send back to {revisit}")
            return {"next_agent": revisit, "revisit": ""}

        pending = [e for e in EXPERTS if e not in notes]
        if pending:
            nxt = pending[0]
        elif "audit" not in notes:
            nxt = "audit"
        elif not state.get("ready") and round_no <= 2:
            nxt = "audit"          # re-audit after the revisit pass
        else:
            nxt = "report"

        # Optional LLM supervisor: only used with a real model (not mock), and
        # constrained to the same valid choices.
        if nxt in ("audit", "report") and llm.detect_provider() != "mock":
            try:
                resp = llm.chat([
                    {"role": "system", "content":
                        "你是多智能体主管。根据当前进度决定下一步：physical/ecological/causal/audit/report。"
                        "只输出 JSON：{\"next\":\"...\"}"},
                    {"role": "user", "content":
                        f"问题：{state['question']}\n已完成：{list(notes)}\n"
                        f"假设：{[h.get('statement') for h in state.get('hypotheses', [])]}\n"
                        f"审计是否就绪：{state.get('ready')}"},
                ], temperature=0.1)
                cand = extract_json(resp.content).get("next")
                if cand in (*EXPERTS, "audit", "report"):
                    nxt = cand
            except Exception:
                pass
        trace.log("supervisor", "plan", next=nxt, done=list(notes))
        return {"next_agent": nxt}

    def expert_node(role: str):
        def run(state: MAState) -> dict:
            note, docs = _ask_expert(role, state, kb, trace)
            notes = dict(state.get("agent_notes", {}))
            notes[role] = note
            evidence = list(state.get("evidence", []))
            seen = {e["doc"]["id"] for e in evidence}
            for d in docs:
                if d["id"] not in seen:
                    seen.add(d["id"])
                    evidence.append({"doc": d, "query": ""})
            trace.log(role, "output", summary=_clip(note.get("summary", ""), 160),
                      confidence=note.get("confidence"), n_docs=len(docs))
            return {"agent_notes": notes, "evidence": evidence}
        return run

    def audit(state: MAState) -> dict:
        sys_p = ("【证据审计智能体】你是科学批判者。逐条判定每个假设"
                 "（supported/refuted/uncertain），并检查四个专家的结论是否一致："
                 "动力、生态、因果之间若冲突，必须指出。证据不足时给出 missing_evidence "
                 "与建议补充的专家（physical/ecological/causal）。只输出 JSON："
                 '{"per_hypothesis":[{"id":"H1","verdict":"...","reason":"..."}],'
                 '"consistency_issues":["..."],"ready":true/false,'
                 '"missing_evidence":["..."],"send_to":"physical|ecological|causal|"}')
        view = {k: v.get("summary", "") for k, v in state.get("agent_notes", {}).items()}
        try:
            resp = llm.chat([
                {"role": "system", "content": sys_p},
                {"role": "user", "content":
                    f"问题：{state['question']}\n假设：{json.dumps(state.get('hypotheses', []), ensure_ascii=False)}\n"
                    f"专家结论：{json.dumps(view, ensure_ascii=False)}\n"
                    f"图像观测：{json.dumps(state.get('image_observations', []), ensure_ascii=False)[:800]}"},
            ])
            data = extract_json(resp.content)
            if not isinstance(data, dict):
                raise ValueError("audit output not object")
        except Exception:
            data = {"per_hypothesis": [], "consistency_issues": [],
                    "ready": True, "missing_evidence": [], "send_to": ""}

        can_return = ORCHESTRATOR.critic_allow_return and state.get("round", 1) < 2
        ready = bool(data.get("ready")) or not can_return
        send_to = data.get("send_to", "") if not ready else ""
        if send_to not in EXPERTS:
            send_to = ""
        trace.log("audit", "output", ready=ready, send_to=send_to,
                  missing=data.get("missing_evidence", []))
        return {"critiques": data, "ready": ready,
                "round": state.get("round", 1) + (0 if ready else 1),
                "missing_evidence": data.get("missing_evidence", []),
                "revisit": send_to,
                "agent_notes": {**state.get("agent_notes", {}), "audit": data}}

    def report(state: MAState) -> dict:
        notes = state.get("agent_notes", {})
        view = "\n".join(f"[{EXPERT_CN.get(k, k)}] {json.dumps(v, ensure_ascii=False)[:800]}"
                        for k, v in notes.items())
        evidence_view = "\n".join(
            f"[{e['doc']['id']}] {e['doc'].get('title','')}：{_clip(e['doc'].get('abstract',''), 160)}"
            for e in state.get("evidence", [])) or "（无证据）"
        sys_p = ("【报告撰写智能体】综合四个专家的结论、审计意见与证据，撰写推演报告。"
                 "结构：## 推演报告 / **结论** / **多智能体推理链** / **证据** / **置信度与数据缺口**。"
                 "引用必须标注 [KB###]；若使用了图像观测，标注 [IMG1]。")
        try:
            resp = llm.chat([{"role": "system", "content": sys_p},
                             {"role": "user", "content":
                                 f"问题：{state['question']}\n专家结论：\n{view}\n"
                                 f"可用证据：\n{evidence_view}"}], max_tokens=4096)
            content = resp.content or ""
        except Exception as exc:  # keep the graph alive; surface the error in state
            content = f"（报告生成失败：{type(exc).__name__}: {exc}）"
        trace.log("report", "output", length=len(content))
        return {"report": content}

    g = StateGraph(MAState)
    g.add_node("hypothesize", hypothesize)
    g.add_node("supervisor", supervisor)
    for role in EXPERTS:
        g.add_node(role, expert_node(role))
    g.add_node("audit", audit)
    g.add_node("report", report)

    g.add_edge(START, "hypothesize")
    g.add_edge("hypothesize", "supervisor")
    for role in (*EXPERTS, "audit"):
        g.add_edge(role, "supervisor")
    g.add_conditional_edges("supervisor",
                            lambda s: s.get("next_agent", "report"),
                            {**{r: r for r in EXPERTS}, "audit": "audit", "report": "report"})
    g.add_edge("report", END)
    return g.compile()


def run(question: str, kb, trace=None, tag: str = "multi", image_observations=None) -> dict:
    from .trace import Trace
    trace = trace or Trace(question, tag=tag)
    app = build_graph(kb, trace)
    final = app.invoke({"question": question, "round": 1, "hypotheses": [],
                        "evidence": [], "agent_notes": {},
                        "image_observations": image_observations or [],
                        "missing_evidence": []})
    trace.log("meta", "end", error=final.get("error", ""),
              report_len=len(final.get("report", "")),
              agents=list(final.get("agent_notes", {})),
              total_tokens=trace.total_tokens)
    path = trace.save()
    return {"state": final, "trace_path": str(path), "trace": trace}
