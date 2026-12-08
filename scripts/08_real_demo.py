"""Full real demo: cases + image + time series + four agents, one question.

Run (repo root, real API key in .env):
    py -3.12 scripts/08_real_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from redtide import config as cfg
from redtide import multi_agent, vision
from redtide.kb import KnowledgeBase
from redtide.series import analyze_series

QUESTION = ("2023 年东海发生了哪些赤潮事件？结合这张显微图像和叶绿素时序数据，"
            "说明现有监测能支持什么结论、不能支持什么结论。")
IMAGE = "assets/samples/val_000.jpg"
SERIES = "data/real/sccoos_scripps_2023_2024.csv"
COLUMN = "Avg_Chloro"


def main():
    cfg.ORCHESTRATOR.critic_allow_return = True
    kb = KnowledgeBase(provider=cfg.RETRIEVAL.embedding_provider)
    kb.ensure()

    image_obs, series_obs = [], []
    image_path = Path(IMAGE)
    if image_path.exists():
        image_obs = [vision.analyze_image(image_path)]
        print("IMAGE:", image_obs[0]["summary"], flush=True)
    series_path = Path(SERIES)
    if series_path.exists():
        series_obs = [analyze_series(series_path, value_column=COLUMN)]
        print("SERIES:", series_obs[0]["summary"], flush=True)

    result = multi_agent.run(QUESTION, kb, tag="real",
                             image_observations=image_obs,
                             timeseries_observations=series_obs)
    state = result["state"]

    print("\n=== agent notes ===", flush=True)
    for role, note in (state.get("agent_notes") or {}).items():
        print(f"[{role}] conf={note.get('confidence', '—')} :: "
              f"{str(note.get('summary', ''))[:300]}", flush=True)
    print(f"\n=== cases: {[c['id'] for c in state.get('cases', [])]} ===", flush=True)
    print("\n=== report ===", flush=True)
    print(state.get("report", ""), flush=True)
    print("\ntrace:", result["trace_path"], flush=True)


if __name__ == "__main__":
    main()
