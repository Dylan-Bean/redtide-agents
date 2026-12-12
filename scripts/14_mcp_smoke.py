"""Exercise the MCP server in a separate process with the official Python SDK."""
import asyncio
import json
import os
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    server = StdioServerParameters(command=sys.executable, args=["mcp/redtide_mcp_server.py"],
                                   env={**os.environ, "LLM_PROVIDER":"mock", "RETRIEVAL_MODE":"bm25"})
    async with stdio_client(server) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            names = [tool.name for tool in (await session.list_tools()).tools]
            print(names)
            assert "reason_about_hab" in names
            for question, status in [("为什么暴雨后易发生赤潮？","not_run"),
                                     ("今天深圳湾水变红，能否确认是有毒赤潮？","insufficient")]:
                result = await session.call_tool("reason_about_hab", {"question":question})
                assert not result.isError
                data = json.loads(result.content[0].text)
                print(data["trace_id"], data["workflow"], data["audit_status"])
                assert data["audit_status"] == status and not data["error"]


if __name__ == "__main__":
    asyncio.run(main())
