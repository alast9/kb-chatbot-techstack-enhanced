"""
tools/__init__.py — Builds a flat list of LangChain BaseTool instances
from a list of Capability instances.
"""
from __future__ import annotations

from capabilities.base import Capability


def build_tools_for_capabilities(capabilities: list) -> list:
    from tools.kg_tools        import build_kg_tools
    from tools.dremio_tools    import build_dremio_tools
    from tools.snowflake_tools import build_snowflake_tools

    tools = []
    for cap in capabilities:
        if cap.name == "knowledge_graph":
            tools.extend(build_kg_tools(cap))
        elif cap.name == "dremio":
            tools.extend(build_dremio_tools(cap))
        elif cap.name == "snowflake":
            tools.extend(build_snowflake_tools(cap))
    return tools
