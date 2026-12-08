"""Multi-agent CLI demo: Supervisor + four domain experts, optional image.

Run:
    py scripts/07_multi_agent_demo.py "为什么暴雨后一周内容易发生赤潮？"
    py scripts/07_multi_agent_demo.py "这张显微图里藻细胞密度是否超阈？" --image path\to.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from redtide import config as cfg
from redtide import multi_agent, vision
from redtide.kb import KnowledgeBase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--image", default="", help="optional microscopy image")
    ap.add_argument("--no-return", action="store_true", help="disable critic send-back")
    args = ap.parse_args()

    cfg.ORCHESTRATOR.critic_allow_return = not args.no_return
    kb = KnowledgeBase(provider=cfg.RETRIEVAL.embedding_provider)
    kb.ensure()

    image_obs = []
    if args.image:
        image_obs = [vision.analyze_image(args.image)]
        print("image:", image_obs[0]["summary"])

    result = multi_agent.run(args.question, kb, tag="multi_cli",
                             image_observations=image_obs)
    state = result["state"]
    print("\n=== agent notes ===")
    for role, note in (state.get("agent_notes") or {}).items():
        print(f"[{role}] {note.get('summary', '')[:200]}")
    print("\n=== report ===")
    print(state.get("report", ""))
    print("\ntrace:", result["trace_path"])


if __name__ == "__main__":
    main()
