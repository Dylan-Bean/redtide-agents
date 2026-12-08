"""Red Tide Multi-Agent Reasoning — demo UI.

Run (from the repo root): streamlit run app/streamlit_app.py

The UI exposes the full pipeline: question → four agents → cited report, with
optional image and CSV inputs that enter the same shared state as structured
multimodal evidence.
"""
import csv
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from redtide import config as cfg
from redtide import llm, multi_agent, vision
from redtide.kb import KnowledgeBase
from redtide.series import analyze_series
from redtide.svg_art import SVGGenerationError, generate_report_svg

st.set_page_config(page_title="Red Tide Multi-Agent Reasoning", page_icon="🌊", layout="wide")

EXAMPLES = [
    "为什么暴雨后一周内容易发生赤潮？请给出机制链条。",
    "监测到米氏凯伦藻 5000 cells/L，是否超过预警阈值？应启动什么级别响应？",
    "2023 年东海发生了哪些赤潮事件？主要藻种和影响是什么？",
    "这份叶绿素监测数据的峰值出现在什么时候？与藻华事件是否一致？",
]


@st.cache_resource(show_spinner="Loading knowledge base and embedding model…")
def get_kb() -> KnowledgeBase:
    kb = KnowledgeBase(provider=cfg.RETRIEVAL.embedding_provider)
    kb.ensure()
    return kb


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


# ---------------- Sidebar ----------------

with st.sidebar:
    st.header("System status")
    provider = llm.detect_provider()
    st.markdown(f"- LLM backend: `{provider}`"
                + (" (no key configured — offline mock mode)" if provider == "mock" else ""))
    st.json(get_kb().stats(), expanded=False)

    st.header("Retrieval")
    cfg.RETRIEVAL.mode = st.selectbox(
        "Mode", ["hybrid", "vector", "bm25"],
        index=["hybrid", "vector", "bm25"].index(cfg.RETRIEVAL.mode),
        help="hybrid = dense embeddings + BM25 fused with RRF")
    cfg.RETRIEVAL.top_k = st.slider("top_k", 2, 8, cfg.RETRIEVAL.top_k)
    cfg.ORCHESTRATOR.critic_allow_return = st.toggle(
        "Allow audit agent to send work back", value=cfg.ORCHESTRATOR.critic_allow_return,
        help="The audit agent may send one named expert back for another pass (max two rounds)")

# ---------------- Main ----------------

st.title("🌊 Red Tide Multi-Agent Reasoning")
st.caption("Supervisor + 动力分析 / 生态识别 / 因果推理 / 证据审计 · LangGraph + hybrid RAG + "
           "function calling + YOLO + time-series analysis")

question = st.text_area("Question", key="question",
                        value=st.session_state.get("question", EXAMPLES[0]), height=80)
cols = st.columns(len(EXAMPLES))
for i, ex in enumerate(EXAMPLES):
    if cols[i].button(f"Example {i + 1}", key=f"ex{i}", help=ex):
        st.session_state["question"] = ex
        st.rerun()

# ---------------- Multimodal evidence ----------------

st.subheader("Optional evidence")
col_img, col_csv = st.columns(2)

image_obs = []
with col_img:
    uploaded = st.file_uploader("Microscopy / remote-sensing image",
                                type=["jpg", "jpeg", "png"], key="image_upload")
    if uploaded:
        suffix = Path(uploaded.name).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as fh:
            fh.write(uploaded.getbuffer())
            image_path = Path(fh.name)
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
    if uploaded_csv:
        upload_dir = Path(__file__).resolve().parent.parent / "data" / "real" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        series_path = upload_dir / f"{uuid.uuid4().hex}.csv"
        series_path.write_bytes(uploaded_csv.getbuffer())
        columns = _csv_columns(series_path)
        if columns:
            value_col = st.selectbox("Value column", columns)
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

if st.button("Run reasoning", type="primary"):
    if not question.strip():
        st.warning("Please enter a question")
    else:
        with st.status("Reasoning in progress…", expanded=True) as status:
            st.write("Supervisor → 动力分析 ∥ 生态识别 → 因果推理 → 证据审计 → 报告…")
            result = multi_agent.run(question, get_kb(), tag="multi",
                                     image_observations=image_obs,
                                     timeseries_observations=series_obs)
            status.update(label="Reasoning complete", state="complete", expanded=False)

        state = result["state"]
        st.session_state["last_result"] = {
            "state": state,
            "trace_events": result["trace"].events,
            "trace_id": result["trace"].run_id,
            "total_tokens": result["trace"].total_tokens,
        }
        st.session_state["generated_svg"] = ""
        st.session_state["svg_generation_error"] = ""
        st.session_state["svg_question"] = state.get("question", question)
        st.session_state["svg_report"] = state.get("report", "")

if last_result := st.session_state.get("last_result"):
    state = last_result["state"]
    if state.get("error"):
        st.error(f"Run failed: {state['error']}")
    st.markdown(state.get("report") or "(no report output)")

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
            with st.expander(f"{labels.get(role, role)} · confidence={note.get('confidence', '—')}",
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
                       data="\n".join(str(e) for e in last_result["trace_events"]),
                       file_name=f"{last_result['trace_id']}.jsonl", mime="application/jsonl")
