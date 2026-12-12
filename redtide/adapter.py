"""Optional Qwen scope classifier. Low-rank update on four output rows only."""
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SCOPES = ("general", "event", "observation", "forecast")
LABELS = "ABCD"
PROMPT = ("Classify the request. A = general science or explanation. "
          "B = specific event attribution or verification. "
          "C = interpret supplied observations, images or tables. "
          "D = forecast future conditions. Output one letter only.")


def load_base(revision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=revision, use_safetensors=True, torch_dtype=torch.float32)
    model.eval().requires_grad_(False)
    return tok, model


def features(tok, model, questions):
    import torch
    labels = [tok.encode(letter, add_special_tokens=False) for letter in LABELS]
    assert all(len(x) == 1 for x in labels)
    rows = [x[0] for x in labels]
    prompts = [tok.apply_chat_template([
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": q[:400]}
    ], add_generation_prompt=True, tokenize=False) for q in questions]
    inputs = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    with torch.no_grad():
        h = model.model(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
                        use_cache=False).last_hidden_state[:, -1].float().contiguous()
        logits = h @ model.get_output_embeddings().weight[rows].float().T
    return h, logits


def adapted(h, logits, a, b):
    # Equivalent to replacing W[ABCD] by W[ABCD] + B @ A, alpha=rank.
    return logits + (h @ a.T) @ b.T


@lru_cache(maxsize=1)
def _load(folder):
    from safetensors.torch import load_file
    root = Path(folder)
    meta = json.loads((root / "router.json").read_text(encoding="utf8"))
    if meta["model"] != MODEL or meta["scopes"] != list(SCOPES) or meta["prompt"] != PROMPT:
        raise ValueError("Incompatible router schema")
    weights = load_file(str(root / "router.safetensors"), device="cpu")
    return *load_base(meta["revision"]), weights["A"], weights["B"]


def predict(question):
    """Return a suggested scope, or None so the regular router can take over."""
    folder = os.getenv("REDTIDE_ROUTER_ADAPTER")
    if not folder or not question.strip():
        return None
    try:
        tok, model, a, b = _load(folder)
        h, logits = features(tok, model, [question])
        return SCOPES[adapted(h, logits, a, b).argmax(dim=1).item()]
    except Exception as exc:
        logging.getLogger(__name__).warning("Router adapter unavailable (%s)", type(exc).__name__)
        return None
