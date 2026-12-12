"""Multi-agent CLI demo: supervisor + four experts, optional image / CSV.

Run:
    py scripts/07_multi_agent_demo.py "为什么暴雨后一周内容易发生赤潮？"
    py scripts/07_multi_agent_demo.py "这张显微图里藻细胞密度是否超阈？" --image path\to.png
    py scripts/07_multi_agent_demo.py "叶绿素峰值和趋势如何？" --series data/real/sccoos_scripps_2023_2024.csv --column Avg_Chloro
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from redtide import config as cfg
from redtide import workflow, vision
from redtide.kb import KnowledgeBase
from redtide.series import analyze_series
from redtide.memory import SessionMemory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--workflow", choices=["auto", "multi"], default="auto")
    ap.add_argument("--scope", choices=["auto", "general", "event", "observation", "forecast"], default="auto")
    ap.add_argument("--session", help="opt-in local session history")
    ap.add_argument("--clear-session", action="store_true")
    ap.add_argument("--image", default="", help="optional microscopy image")
    ap.add_argument("--series", default="", help="optional monitoring CSV")
    ap.add_argument("--column", default="", help="numeric column to analyse")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--no-return", action="store_true", help="disable audit send-back")
    ap.add_argument("--checkpoint-id", help="stable local ID for a multi-agent graph")
    ap.add_argument("--resume", action="store_true", help="resume the same question and --checkpoint-id")
    args = ap.parse_args()
    if args.resume and not args.checkpoint_id:
        ap.error("--resume requires --checkpoint-id")
    memory = SessionMemory(args.session) if args.session else None
    if args.clear_session:
        if not memory:
            ap.error("--clear-session requires --session")
        memory.clear()
        return
    if not args.question:
        ap.error("question required")

    cfg.ORCHESTRATOR.critic_allow_return = not args.no_return
    kb = KnowledgeBase(provider=cfg.RETRIEVAL.embedding_provider)
    kb.ensure()

    image_obs, series_obs = [], []
    if args.image:
        image_obs = [vision.analyze_image(args.image)]
        print("image:", image_obs[0]["summary"])
    if args.series:
        series_obs = [analyze_series(args.series, args.column or None, args.threshold)]
        print("series:", series_obs[0]["summary"])

    result = workflow.run(args.question, kb, tag="cli", workflow="multi" if args.checkpoint_id else args.workflow,
                             checkpoint_id=args.checkpoint_id, resume=args.resume,
                             image_observations=image_obs,
                             timeseries_observations=series_obs,
                             history_context=memory.context() if memory else "", task_scope=args.scope)
    state = result["state"]
    if memory:
        memory.append(state)
    print("workflow:", state.get("workflow"), "scope:", state.get("task_scope"))
    print("audit:", state.get("audit_status"))
    print("citation check:", state.get("citation_check"))
    print("\n=== agent notes ===")
    for role, note in (state.get("agent_notes") or {}).items():
        print(f"[{role}] {note.get('summary', '')[:200]}")
    print(f"\n=== cases: {[c['id'] for c in state.get('cases', [])]} ===")
    print("\n=== report ===")
    print(state.get("report", ""))
    print("\ntrace:", result["trace_path"])


if __name__ == "__main__":
    main()
