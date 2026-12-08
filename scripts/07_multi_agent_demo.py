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
from redtide import multi_agent, vision
from redtide.kb import KnowledgeBase
from redtide.series import analyze_series


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--image", default="", help="optional microscopy image")
    ap.add_argument("--series", default="", help="optional monitoring CSV")
    ap.add_argument("--column", default="", help="numeric column to analyse")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--no-return", action="store_true", help="disable audit send-back")
    args = ap.parse_args()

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

    result = multi_agent.run(args.question, kb, tag="multi_cli",
                             image_observations=image_obs,
                             timeseries_observations=series_obs)
    state = result["state"]
    print("\n=== agent notes ===")
    for role, note in (state.get("agent_notes") or {}).items():
        print(f"[{role}] {note.get('summary', '')[:200]}")
    print(f"\n=== cases: {[c['id'] for c in state.get('cases', [])]} ===")
    print("\n=== report ===")
    print(state.get("report", ""))
    print("\ntrace:", result["trace_path"])


if __name__ == "__main__":
    main()
