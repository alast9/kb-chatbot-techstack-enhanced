"""tools/dremio_tools.py — LangChain tool wrapper for DremioCapability."""
from __future__ import annotations

import json
from typing import Any, Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field


class _DremioSqlArgs(BaseModel):
    sql:         str = Field(..., description="SQL SELECT to execute against Dremio Cloud customer360")
    description: str = Field(default="", description="What this query computes")


class DremioRunSqlTool(BaseTool):
    name: str = "dremio_run_sql"
    description: str = (
        "Execute a SQL SELECT against Dremio Cloud customer360. "
        "Use for: top customers by revenue, monthly order trends, "
        "most returned products, average order value by state, membership breakdown. "
        "Note: first query may take ~40s while the Dremio engine starts. "
        "Full table path: \"dremio_samples\".\"customer360\".\"<table>\"."
    )
    args_schema: Type[BaseModel] = _DremioSqlArgs
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self, sql: str, description: str = "") -> str:
        result = self.cap.handle_tool("dremio_run_sql",
                                      {"sql": sql, "description": description})
        return json.dumps(result, default=str)

    async def _arun(self, sql: str, description: str = "") -> str:
        return self._run(sql, description)


def build_dremio_tools(cap) -> list[BaseTool]:
    return [DremioRunSqlTool(cap=cap)]
