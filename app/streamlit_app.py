"""Red Tide Multi-Agent Reasoning — demo UI.

Run (from the repo root): streamlit run app/streamlit_app.py

The UI runs the full graph — question → six agents → cited report — with
optional image and CSV inputs that enter the same shared state as structured
multimodal evidence. Sample evidence can be loaded with one button, so the
multimodal branch can be tried without uploading a file.
"""
import csv
import json
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from redtide import config as cfg
from redtide import llm, multi_agent, vision
from redtide.kb import KnowledgeBase
from redtide.series import analyze_series
from redtide.svg_art import SVGGenerationError, generate_report_svg
from redtide.claim_review import review_claims
from redtide import workflow

SAMPLE_IMAGE = ROOT / "assets" / "samples" / "val_000.jpg"
SAMPLE_SERIES = ROOT / "data" / "real" / "sccoos_scripps_2023_2024.csv"

st.set_page_config(page_title="Red Tide Multi-Agent Reasoning", page_icon="🌊", layout="wide")

EXAMPLES = [
    "为什么暴雨后一周内容易发生赤潮？请给出机制链条。",
    "监测到米氏凯伦藻 5000 cells/L，是否超过预警阈值？应启动什么级别响应？",
    "2023 年东海发生了哪些赤潮事件？主要藻种和影响是什么？",
    "这张显微图里藻细胞密度如何？能直接判定赤潮等级吗？",          # + 示例图像
    "这份叶绿素监测数据的峰值出现在什么时候？与藻华事件是否一致？",   # + 示例时序
    "赤潮发生后溶解氧下降，能否说明赤潮是低氧的唯一原因？",
]


@st.cache_resource(show_spinner="Loading knowledge base…")
def get_kb() -> KnowledgeBase:
    return KnowledgeBase(provider=cfg.RETRIEVAL.embedding_provider)


def _csv_columns(path: Path) -> list[str]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        rows = list(reader)
    if not rows:
        return []
    header = rows[0]
    cols = []
    for i, col in enumerate(header[1:], start=1):
        numeric = 0
        for row in rows[1:]:
            try:
                float(row[i])
                numeric += 1
            except (IndexError, ValueError):
                pass
        if numeric >= 3:
            cols.append(col)
    return cols


provider = llm.detect_provider()
if provider != "mock":
    cfg.RETRIEVAL.mode = "hybrid"
st.title("RedTide · 海洋生态助手")
st.caption("直接提问，或附上显微图像、监测 CSV。系统会自动选择检索与分析方式。")
if provider == "mock":
    st.info("当前为离线流程演示，未调用真实大模型。")
for message in st.session_state.get("dialog", [])[:-2]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

st.session_state.setdefault("question", "")
question = st.text_area("Question", key="question", placeholder="例如，为什么暴雨后容易出现赤潮？", label_visibility="collapsed", height=80)

# An example may switch on the sample evidence its question is about.
EXAMPLE_EVIDENCE = {3: "sample_image", 4: "sample_series"}


def _load_example(idx: int):
    """on_click callback: it runs before widgets are instantiated, so the
    question box shows the example in the same rerun."""
    st.session_state["question"] = EXAMPLES[idx]
    st.session_state["sample_image"] = idx == 3
    st.session_state["sample_series"] = idx == 4


def _set_sample(key: str, value: bool):
    st.session_state[key] = value


for start in range(0, 3, 3):
    ex_cols = st.columns(3)
    for offset, ex in enumerate(EXAMPLES[start:start + 3]):
        idx = start + offset
        ex_cols[offset].button(f"Example {idx + 1}", key=f"ex{idx}", help=ex,
                               on_click=_load_example, args=(idx,))
        ex_cols[offset].caption(ex if len(ex) <= 30 else ex[:30] + "…")

# ---------------- Multimodal evidence ----------------

with st.expander("添加图像或 CSV · 可选", expanded=False):
    col_img, col_csv = st.columns(2)

    image_obs = []
    with col_img:
        uploaded = st.file_uploader("Microscopy / remote-sensing image",
                                    type=["jpg", "jpeg", "png"], key="image_upload")
        b_load, b_clear = st.columns(2)
        b_load.button("Use sample image", key="sample_image_on",
                      help="assets/samples/val_000.jpg (synthetic microscopy)",
                      on_click=_set_sample, args=("sample_image", True))
        b_clear.button("Clear sample", key="sample_image_off",
                       on_click=_set_sample, args=("sample_image", False))

        image_path = None
        if uploaded:
            suffix = Path(uploaded.name).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as fh:
                fh.write(uploaded.getbuffer())
                image_path = Path(fh.name)
        elif st.session_state.get("sample_image"):
            image_path = SAMPLE_IMAGE
            st.caption(f"Sample image: {SAMPLE_IMAGE.name} (synthetic microscopy)")

        if image_path:
            try:
                obs = vision.analyze_image(image_path)
                image_obs = [obs]
                st.image(vision.annotate(image_path, obs), caption="Detected targets",
                         use_container_width=True)
                st.json({k: obs[k] for k in ("method", "count", "density_per_100k_px",
                                             "coverage", "uncertainty", "summary")},
                        expanded=False)
            except Exception as exc:
                st.warning(f"Image analysis failed: {type(exc).__name__}: {exc}")

    series_obs = []
    with col_csv:
        uploaded_csv = st.file_uploader("Monitoring time series (CSV)", type=["csv"], key="csv_upload")
        b_load, b_clear = st.columns(2)
        b_load.button("Use sample series", key="sample_series_on",
                      help="SCCOOS / CalHABMAP Scripps Pier weekly data, 2023–2024",
                      on_click=_set_sample, args=("sample_series", True))
        b_clear.button("Clear sample", key="sample_series_off",
                       on_click=_set_sample, args=("sample_series", False))

        series_path = None
        if uploaded_csv:
            upload_dir = ROOT / "data" / "real" / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            series_path = upload_dir / f"{uuid.uuid4().hex}.csv"
            series_path.write_bytes(uploaded_csv.getbuffer())
        elif st.session_state.get("sample_series"):
            series_path = SAMPLE_SERIES
            st.caption(f"Sample series: {SAMPLE_SERIES.name}")

        if series_path:
            columns = _csv_columns(series_path)
            if columns:
                default_col = "Avg_Chloro" if "Avg_Chloro" in columns else columns[0]
                value_col = st.selectbox("Value column", columns,
                                         index=columns.index(default_col))
                threshold = st.number_input("Threshold (optional, 0 = off)", value=0.0)
                try:
                    obs = analyze_series(series_path, value_column=value_col,
                                         threshold=threshold or None)
                    series_obs = [obs]
                    st.json({k: obs[k] for k in ("value_column", "n", "start", "end",
                                                 "max", "trend", "changepoint", "summary")},
                            expanded=False)
                except Exception as exc:
                    st.warning(f"Series analysis failed: {type(exc).__name__}: {exc}")
            else:
                st.warning("No numeric column found in the CSV")

# ---------------- Run ----------------

if st.button("发送", type="primary", key="send"):
    if not question.strip():
        st.warning("Please enter a question")
    else:
        with st.status("Reasoning in progress…", expanded=True) as status:
            st.write("Selecting task scope and reasoning workflow…")
            result = workflow.run(question, get_kb(), tag="ui", history_context=json.dumps(st.session_state.get("dialog", [])[-4:],ensure_ascii=False)[-2800:],
                                     image_observations=image_obs,
                                     timeseries_observations=series_obs)
            status.update(label="Reasoning complete", state="complete", expanded=False)

        state = result["state"]
        if state.get("report"):
            st.session_state["dialog"] = (st.session_state.get("dialog",[]) + [
                {"role":"user","content":question},{"role":"assistant","content":state["report"]}])[-12:]
        st.session_state["last_result"] = {
            "state": state,
            "trace_events": result["trace"].events,
            "trace_id": result["trace"].run_id,
            "total_tokens": result["trace"].total_tokens,
        }
        st.session_state["claim_review"] = None
        st.session_state["generated_svg"] = ""
        st.session_state["svg_generation_error"] = ""
        st.session_state["svg_question"] = state.get("question", question)
        st.session_state["svg_report"] = state.get("report", "")

if last_result := st.session_state.get("last_result"):
    state = last_result["state"]
    if state.get("error"):
        st.error(f"Run failed: {state['error']}")
    with st.chat_message("user"):
        st.write(state["question"])
    with st.chat_message("assistant"):
        st.markdown(state.get("report") or "未收到回答，请检查模型连接。")
        for doc in state.get("web_evidence", []):
            st.link_button(doc["id"]+" · "+doc["title"][:80],doc["url"])
        if any(e.get("action")=="tool_error" and e.get("tool")=="kb_search" for e in last_result["trace_events"]):
            st.caption("本地检索未完整执行，请检查向量模型。当前回答可能仅使用了通用知识或网络资料。")
        if any(e.get("action")=="lookup_error" for e in last_result["trace_events"]) and not state.get("web_evidence"):
            st.caption("未检索到可核实的网络资料，本次回答不代表现场确认。")

    st.caption(f"Workflow: {state.get('workflow', 'unknown')} · Task scope: {state.get('task_scope', 'unknown')} · Audit status: {state.get('audit_status', 'unknown')}")
    with st.expander("来源、工具调用与推理记录", expanded=False):
        st.caption("Audit describes evidence review, not a calibrated probability. An unverified sighting cannot establish toxicity.")
        if state.get("citation_check"):
            with st.expander("Evidence provenance & claim review candidates", expanded=True):
                st.json(state["citation_check"])
                st.caption("ID provenance and lexical triage only; semantic entailment is not certified.")
                if provider != "mock" and st.button("Review cited claims with model"):
                    facts = []
                    for note in state.get("agent_notes", {}).values():
                        for fact in note.get("tool_facts", []) or []:
                            if fact not in facts:
                                facts.append(fact)
                    st.session_state["claim_review"] = review_claims(state.get("report", ""), state, facts)
                if st.session_state.get("claim_review"):
                    st.json(st.session_state["claim_review"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("KB evidence", f"{len(state.get('evidence', []))} docs")
        m2.metric("Real cases", f"{len(state.get('cases', []))} events")
        m3.metric("Rounds", state.get("round", 1))
        m4.metric("tokens", last_result["total_tokens"])

        notes = state.get("agent_notes") or {}
        if notes:
            st.subheader("Multi-agent trace")
            labels = {"physical": "① 动力分析", "ecological": "② 生态识别",
                      "causal": "③ 因果推理", "audit": "④ 证据审计"}
            for role, note in notes.items():
                with st.expander(f"{labels.get(role, role)} · self-rating (uncalibrated)={note.get('confidence', '—')}",
                                 expanded=(role in ("causal", "audit"))):
                    if role == "audit":
                        st.json(note, expanded=False)
                    else:
                        st.write(note.get("summary", ""))
                        if note.get("citations"):
                            st.caption("citations: " + ", ".join(note["citations"]))
                        if note.get("case_ids"):
                            st.caption("cases: " + ", ".join(note["case_ids"]))
                        if note.get("edges"):
                            st.json(note["edges"], expanded=False)

        st.subheader("Report figure (SVG)")
        st.caption("Generated on demand as SVG markup and rendered after sanitization.")
        if st.button("Generate report figure", key="generate_report_svg"):
            st.session_state["svg_generation_error"] = ""
            with st.spinner("Generating SVG figure…"):
                try:
                    st.session_state["generated_svg"] = generate_report_svg(
                        st.session_state["svg_question"], st.session_state["svg_report"])
                except SVGGenerationError as exc:
                    st.session_state["svg_generation_error"] = str(exc)
        if st.session_state.get("svg_generation_error"):
            st.error(st.session_state["svg_generation_error"])
        if st.session_state.get("generated_svg"):
            st.html(st.session_state["generated_svg"])
            st.download_button("Download SVG figure", data=st.session_state["generated_svg"],
                               file_name="redtide-report.svg", mime="image/svg+xml")

        with st.expander("🔍 Trajectory (what each agent did, step by step)"):
            for e in last_result["trace_events"]:
                icon = {"llm_response": "🧠", "tool_call": "🔧",
                        "tool_result": "📄", "output": "✅", "plan": "🧭"}.get(e["action"], "•")
                brief = {k: v for k, v in e.items() if k not in ("t", "run_id") and v != ""}
                st.markdown(f"`{icon} {e['agent']} · {e['action']}`  \n"
                            f"```\n{str(brief)[:400]}\n```")
        st.download_button("Download trajectory JSONL",
                           data="\n".join(json.dumps(e, ensure_ascii=False) for e in last_result["trace_events"]),
                           file_name=f"{last_result['trace_id']}.jsonl", mime="application/jsonl")
