"""MCP server: exposes the same knowledge-base tools over the MCP protocol.

Why this matters: wrap the tools once, use them everywhere —
1. this project's agents call the executor in-process;
2. any MCP client (Claude Code / Claude Desktop / other agent frameworks)
   connects over stdio and gets the same tools.

Run: py mcp/redtide_mcp_server.py
  (stdio mode: no output and a hanging process means it is waiting for a
   client — that is normal; Ctrl+C to exit)
Connect Claude Code: merge the repo-root .mcp.json into your project
  (Windows users: change `command` from python to py)
Protocol self-test: py scripts/04_test_mcp.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.fastmcp import FastMCP   # noqa: E402

from redtide.config import RETRIEVAL
from redtide.kb import KnowledgeBase     # noqa: E402
from redtide.tools import make_executor  # noqa: E402

kb = KnowledgeBase(provider=RETRIEVAL.embedding_provider)
kb.ensure()
# 预热：在主线程先跑一次嵌入，提前初始化 CUDA 上下文。
# 否则首个 tools/call 在 anyio 工作线程里首次初始化 CUDA，
# Windows 上（torch 2.x）可能死锁——这是本机踩过的真实坑。
if RETRIEVAL.mode != "bm25":
    kb.embedder.embed_query("预热")

executor = make_executor(kb)

mcp = FastMCP("redtide-kb")


@mcp.tool()
def kb_search(query: str, top_k: int = 3) -> str:
    """在赤潮领域知识库中做语义检索，返回最相关条目（标题、摘要、相似度）。"""
    return executor("kb_search", {"query": query, "top_k": top_k})


@mcp.tool()
def kb_stats() -> str:
    """查看知识库统计：条目总数与分类分布。"""
    return executor("kb_stats", {})


@mcp.tool()
def check_warning_threshold(species: str, cell_density: float) -> str:
    """按预警阈值表判定实测细胞密度（cells/L）是否超阈、超阈倍数与响应级别。"""
    return executor("check_warning_threshold",
                    {"species": species, "cell_density": cell_density})


@mcp.tool()
def analyze_timeseries(path: str, value_column: str = "", threshold: float | None = None) -> str:
    """分析监测时序 CSV：峰值、趋势、突变点、月度均值与超阈情况。"""
    args = {"path": path}
    if value_column:
        args["value_column"] = value_column
    if threshold is not None:
        args["threshold"] = threshold
    return executor("analyze_timeseries", args)


@mcp.tool()
def case_search(query: str = "", year: int | None = None, sea_area: str = "",
                species: str = "", top_k: int = 5) -> str:
    """检索《中国海洋灾害公报》记录的真实赤潮事件（年份、海域、藻种、面积、来源）。"""
    args = {"query": query, "top_k": top_k}
    if year is not None:
        args["year"] = year
    if sea_area:
        args["sea_area"] = sea_area
    if species:
        args["species"] = species
    return executor("case_search", args)


@mcp.tool()
def reason_about_hab(question: str, scope: str = "auto", workflow: str = "auto") -> str:
    """Run task-aware domain reasoning; select workflow=multi for the full graph.
    No live observations are implied. Uses the configured LLM provider."""
    from redtide.workflow import run
    result = run(question, kb, task_scope=scope, workflow=workflow)
    state = result["state"]
    return json.dumps({"trace_id": result["trace"].run_id, "error": state.get("error"),
                       "missing_evidence": state.get("missing_evidence", []),
                       "report": state.get("report"), "audit_status": state.get("audit_status"),
                       "workflow": state.get("workflow"), "task_scope": state.get("task_scope"), "citation_check": state.get("citation_check")}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
