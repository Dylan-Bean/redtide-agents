"""Central configuration: every knob lives in this file.

Set them through environment variables (.env) — no code changes needed:

  LLM_PROVIDER / LLM_MODEL    which model answers (empty provider = auto-detect;
                              with no key at all the system runs offline in mock mode)
  RETRIEVAL_MODE              hybrid | vector | bm25
  RETRIEVAL_TOP_K             entries returned by one kb_search call
  CRITIC_ALLOW_RETURN         may the audit agent send one expert back (max two rounds)
"""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class LLMConfig:
    # Empty provider auto-detects, in this order:
    #   DEEPSEEK_API_KEY present       -> deepseek (official OpenAI-compatible API)
    #   ZHIPUAI_API_KEY present        -> zhipu (official SDK)
    #   ANTHROPIC_AUTH_TOKEN present   -> anthropic_compat (Coding Plan / gateway)
    #   none of the keys               -> mock (deterministic offline model)
    provider: str = os.getenv("LLM_PROVIDER", "")
    model: str = os.getenv("LLM_MODEL", "")  # empty = provider default
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    # 4096: real models writing structured JSON routinely need more than 2048
    # tokens; truncation breaks JSON parsing downstream
    max_tokens: int = _env_int("LLM_MAX_TOKENS", 4096)
    # Thinking effort: GLM-5.x always thinks and a heavy default starves the
    # output budget (zero answer tokens); "low" prioritizes the final answer.
    # "default" omits the thinking field for models that reject it.
    # One of: low | high | max | default
    thinking: str = os.getenv("LLM_THINKING", "low")


@dataclass
class RetrievalConfig:
    # local = local BGE Chinese model (free, offline, reproducible); zhipu = GLM embedding-3
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local")
    top_k: int = _env_int("RETRIEVAL_TOP_K", 4)     # default depth of one kb_search call
    mode: str = os.getenv("RETRIEVAL_MODE", "hybrid")  # hybrid | vector | bm25


@dataclass
class OrchestratorConfig:
    # When the audit agent judges evidence insufficient it may send one named
    # expert back for another pass; the graph forces a report after two rounds.
    critic_allow_return: bool = _env_bool("CRITIC_ALLOW_RETURN", True)


LLM = LLMConfig()
RETRIEVAL = RetrievalConfig()
ORCHESTRATOR = OrchestratorConfig()

EXPANDED = ROOT / "knowledge" / "expanded.jsonl"
KB_CORPUS = Path(os.getenv("KB_CORPUS", str(EXPANDED if EXPANDED.exists() else ROOT / "knowledge" / "corpus.jsonl"))).resolve()
KB_DIR = ROOT / "knowledge" / "index"
TRACE_DIR = ROOT / "traces"
