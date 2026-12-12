"""Fit a bilingual routing-only LoRA update on a frozen Qwen output projection."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redtide.adapter import MODEL, SCOPES, PROMPT, adapted, features, load_base

# Hand-authored development prompts, not records of observed incidents.
TRAIN = {
    "general": [
        "解释近岸水体富营养化", "为什么暴雨后常出现水华？", "海风怎样影响海水混合？",
        "赤潮总是红的吗？", "说说叶绿素和藻类的关系", "什么是藻华？",
        "How do tides affect mixing?", "Explain ocean stratification.", "Why can blooms recur?",
        "Are all blooms toxic?", "What is chlorophyll?", "Describe the roles of light and nutrients."],
    "event": [
        "昨天深圳湾为什么变色？", "大鹏湾这次赤潮是真的吗？", "上周码头为什么出现死鱼？",
        "今年厦门湾红水是不是排污引起的？", "请查证今天的海滩警报", "查一下青岛上月的绿潮成因",
        "Did a bloom cause last night's fish kill?", "What turned this bay brown yesterday?",
        "Check today's warning for this beach.", "Was sewage responsible at the harbor last week?",
        "Verify the recent bloom in Miami.", "What caused the 2020 discoloration off California?"],
    "observation": [
        "分析上传的显微图", "计算表格中的盐度变化", "看看这段数据有没有异常",
        "附件照片中有多少细胞？", "请读一下我的传感器记录", "比较图中两个时间点的颜色",
        "Count the cells in this photo.", "Check the attached measurements for outliers.",
        "Read this CSV and report the peak.", "Interpret my microscopy image.",
        "Plot the supplied salinity series.", "Find changes in this sensor log."],
    "forecast": [
        "明天还会有藻华吗？", "预测下周盐度", "这片海未来三天有风险吗？",
        "预计什么时候会退潮？", "能估计下一次水华的时间吗？", "下个月水温会怎样？",
        "Will the bloom reach shore tomorrow?", "Predict next week's oxygen.",
        "Estimate next month's risk.", "How soon could the next bloom arrive?",
        "Forecast the coming tide.", "Will temperatures rise in the next two days?"],
}
TEST = {
    "general": ["为何水温升高会改变浮游植物群落？", "氮磷比有什么生态意义？",
                "Explain coastal upwelling.", "Can plankton affect water clarity?"],
    "event": ["查明珠江口昨日海水发绿的原因", "上周三亚港鱼群死亡与藻华有关吗？",
              "Investigate Sunday's red patch in Monterey.", "Was this morning's closure due to algae?"],
    "observation": ["请定位这份监测文件中的峰值", "我的水样照片里有哪些可见特征？",
                    "Summarize the temperature readings I uploaded.", "Identify anomalies in these frames."],
    "forecast": ["请估算接下来七天的透明度", "后天海边会出现低氧吗？",
                 "Will the red patch grow by Friday?", "Estimate oxygen 48 hours ahead."],
}


def rows(data):
    return [(question, i) for i, name in enumerate(SCOPES) for question in data[name]]


def fit(h, base, target, steps=200):
    import torch
    rank = 3
    a = torch.nn.Parameter(torch.randn(rank, h.size(1)) * 0.01)
    b = torch.nn.Parameter(torch.zeros(len(SCOPES), rank))
    optimizer = torch.optim.AdamW([a, b], lr=0.015)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(adapted(h, base, a, b), target)
        loss.backward()
        optimizer.step()
    return a.detach(), b.detach()


def main():
    import torch
    from huggingface_hub import HfApi
    from safetensors.torch import save_file, load_file
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=ROOT / "runs/router")
    ap.add_argument("--revision", help="Pinned model commit, defaults to resolved HF head")
    args = ap.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    revision = args.revision or HfApi().model_info(MODEL).sha
    print("Base", MODEL, revision, flush=True)
    tok, model = load_base(revision)
    train, test = rows(TRAIN), rows(TEST)
    assert len({q for q, _ in train + test}) == len(train) + len(test)

    def encode(items):
        batches = [features(tok, model, [q for q, _ in items[i:i + 8]])
                   for i in range(0, len(items), 8)]
        return tuple(torch.cat(t) for t in zip(*batches))

    h, base = encode(train)
    target = torch.tensor([i for _, i in train])
    a, b = fit(h, base, target)
    assert not any(p.requires_grad for p in model.parameters())
    assert torch.isfinite(b).all() and b.abs().sum() > 0
    args.output.mkdir(parents=True, exist_ok=True)
    path = str(args.output / "router.safetensors")
    save_file({"A": a, "B": b}, path)
    weights = load_file(path)
    h, base = encode(test)
    scores = adapted(h, base, weights["A"], weights["B"])
    assert torch.allclose(scores, adapted(h, base, a, b))
    output = [{"question": q, "gold": SCOPES[i], "base": SCOPES[x], "adapter": SCOPES[y]}
              for (q, i), x, y in zip(test, base.argmax(1).tolist(), scores.argmax(1).tolist())]
    counts = {k: sum(r[k] == r["gold"] for r in output) for k in ("base", "adapter")}
    meta = dict(model=MODEL, revision=revision, scopes=SCOPES, prompt=PROMPT,
                rank=len(a), trained=a.numel() + b.numel(), train_n=len(train),
                test_n=len(test), correct=counts)
    print(json.dumps(meta), flush=True)
    for file, data in [("router.json", meta), ("predictions.json", output)]:
        (args.output / file).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
