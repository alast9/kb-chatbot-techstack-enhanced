"""tools/snowflake_tools.py — LangChain tool wrapper for SnowflakeCapability."""
from __future__ import annotations

import json
from typing import Any, Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field


class _SnowflakeSqlArgs(BaseModel):
    sql:         str = Field(..., description="SQL SELECT to execute against Snowflake DEMO_DB")
    description: str = Field(default="", description="What this query computes")


class _SnowflakeSchemaArgs(BaseModel):
    database: str = Field(default="DEMO_DB", description="Snowflake database name")
    schema:   str = Field(default="PUBLIC",  description="Snowflake schema name")


class SnowflakeRunSqlTool(BaseTool):
    name: str = "snowflake_run_sql"
    description: str = (
        "Execute a SQL SELECT against Snowflake DEMO_DB.PUBLIC. "
        "Tables: CUSTOMERS (100 rows), ORDERS. "
        "Use for customer counts, top spenders, order analysis."
    )
    args_schema: Type[BaseModel] = _SnowflakeSqlArgs
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self, sql: str, description: str = "") -> str:
        result = self.cap.handle_tool("snowflake_run_sql",
                                      {"sql": sql, "description": description})
        return json.dumps(result, default=str)

    async def _arun(self, sql: str, description: str = "") -> str:
        return self._run(sql, description)


class SnowflakeGetSchemaTool(BaseTool):
    name: str = "snowflake_get_schema"
    description: str = (
        "Discover tables, columns, and types available in a Snowflake database/schema."
    )
    args_schema: Type[BaseModel] = _SnowflakeSchemaArgs
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self, database: str = "DEMO_DB", schema: str = "PUBLIC") -> str:
        result = self.cap.handle_tool("snowflake_get_schema",
                                      {"database": database, "schema": schema})
        return json.dumps(result, default=str)

    async def _arun(self, database: str = "DEMO_DB", schema: str = "PUBLIC") -> str:
        return self._run(database, schema)


def build_snowflake_tools(cap) -> list[BaseTool]:
    return [SnowflakeRunSqlTool(cap=cap), SnowflakeGetSchemaTool(cap=cap)]
