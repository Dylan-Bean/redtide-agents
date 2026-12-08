"""Real (non-mock) multi-agent demo. Edit QUESTIONS / IMAGE below as needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from redtide import config as cfg
from redtide import multi_agent, vision
from redtide.kb import KnowledgeBase

QUESTION = "为什么暴雨后一周内容易发生赤潮？请给出机制链条。"
IMAGE = "data/algae_synth/images/val/val_000.jpg"   # set "" to disable


def main():
    cfg.ORCHESTRATOR.critic_allow_return = True
    kb = KnowledgeBase(provider=cfg.RETRIEVAL.embedding_provider)
    kb.ensure()

    image_obs = []
    if IMAGE and Path(IMAGE).exists():
        image_obs = [vision.analyze_image(IMAGE)]
        print("IMAGE:", image_obs[0]["summary"], flush=True)

    result = multi_agent.run(QUESTION, kb, tag="real", image_observations=image_obs)
    state = result["state"]

    print("\n=== agent notes ===", flush=True)
    for role, note in (state.get("agent_notes") or {}).items():
        print(f"[{role}] conf={note.get('confidence', '—')} :: "
              f"{str(note.get('summary', ''))[:300]}", flush=True)
    print("\n=== report ===", flush=True)
    print(state.get("report", ""), flush=True)
    print("\ntrace:", result["trace_path"], flush=True)


if __name__ == "__main__":
    main()
