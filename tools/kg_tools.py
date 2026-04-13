"""
tools/kg_tools.py — LangChain tool wrappers for KnowledgeGraphCapability.

Each tool is a thin adapter: _run() delegates to cap.handle_tool(name, inputs).
No capability logic is duplicated here.
"""
from __future__ import annotations

import json
from typing import Any, Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field


def _result(cap, name: str, inputs: dict) -> str:
    result = cap.handle_tool(name, inputs)
    return json.dumps(result, default=str)


# ── Argument schemas ──────────────────────────────────────────────────────────

class _NoArgs(BaseModel):
    pass

class _LobName(BaseModel):
    lob_name: str = Field(..., description="Name of the Line of Business")

class _UserName(BaseModel):
    user_name: str = Field(..., description="User name to look up")

class _Term(BaseModel):
    term: str = Field(..., description="Search keyword")

class _Cypher(BaseModel):
    cypher: str = Field(..., description="Raw Cypher query to execute against Neo4j")

class _DescribeEntity(BaseModel):
    name: str = Field(..., description="Entity name to describe")
    entity_type: str = Field(default="application",
                             description="'application' or 'cost_center'")

class _SearchKnowledge(BaseModel):
    query: str  = Field(..., description="Semantic search query")
    entity_type: str = Field(default="", description="Optional: 'application' or 'cost_center'")
    top_k: int  = Field(default=5, description="Number of results to return")

class _SqlQuery(BaseModel):
    sql: str         = Field(..., description="SQL SELECT to execute against DuckDB cost analytics")
    description: str = Field(default="", description="What this query computes")


# ── Tool classes ──────────────────────────────────────────────────────────────

class KGGetStatsTool(BaseTool):
    name: str = "kg_get_stats"
    description: str = "KB graph counts: users, applications, cost centers, LOBs."
    args_schema: Type[BaseModel] = _NoArgs
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self) -> str:
        return _result(self.cap, "kg_get_stats", {})

    async def _arun(self) -> str:
        return self._run()


class KGGetAllLobsTool(BaseTool):
    name: str = "kg_get_all_lobs"
    description: str = "List all Lines of Business with cost center counts."
    args_schema: Type[BaseModel] = _NoArgs
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self) -> str:
        return _result(self.cap, "kg_get_all_lobs", {})

    async def _arun(self) -> str:
        return self._run()


class KGGetCostCentersForLobTool(BaseTool):
    name: str = "kg_get_cost_centers_for_lob"
    description: str = "Cost centers in a Line of Business."
    args_schema: Type[BaseModel] = _LobName
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self, lob_name: str) -> str:
        return _result(self.cap, "kg_get_cost_centers_for_lob", {"lob_name": lob_name})

    async def _arun(self, lob_name: str) -> str:
        return self._run(lob_name)


class KGGetAppsForLobTool(BaseTool):
    name: str = "kg_get_apps_for_lob"
    description: str = "All applications in a Line of Business."
    args_schema: Type[BaseModel] = _LobName
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self, lob_name: str) -> str:
        return _result(self.cap, "kg_get_apps_for_lob", {"lob_name": lob_name})

    async def _arun(self, lob_name: str) -> str:
        return self._run(lob_name)


class KGGetUserAppsTool(BaseTool):
    name: str = "kg_get_user_apps"
    description: str = "Applications a user has access to."
    args_schema: Type[BaseModel] = _UserName
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self, user_name: str) -> str:
        return _result(self.cap, "kg_get_user_apps", {"user_name": user_name})

    async def _arun(self, user_name: str) -> str:
        return self._run(user_name)


class KGSearchApplicationTool(BaseTool):
    name: str = "kg_search_application"
    description: str = "Find an application by keyword — returns app_id for SQL queries."
    args_schema: Type[BaseModel] = _Term
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self, term: str) -> str:
        return _result(self.cap, "kg_search_application", {"term": term})

    async def _arun(self, term: str) -> str:
        return self._run(term)


class KGRunCypherTool(BaseTool):
    name: str = "kg_run_cypher"
    description: str = "Raw Cypher against Neo4j for complex graph traversals."
    args_schema: Type[BaseModel] = _Cypher
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self, cypher: str) -> str:
        return _result(self.cap, "kg_run_cypher", {"cypher": cypher})

    async def _arun(self, cypher: str) -> str:
        return self._run(cypher)


class KGDescribeEntityTool(BaseTool):
    name: str = "kg_describe_entity"
    description: str = "Describe an application or cost center ('what does X do?')."
    args_schema: Type[BaseModel] = _DescribeEntity
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self, name: str, entity_type: str = "application") -> str:
        return _result(self.cap, "kg_describe_entity",
                       {"name": name, "entity_type": entity_type})

    async def _arun(self, name: str, entity_type: str = "application") -> str:
        return self._run(name, entity_type)


class KGSearchKnowledgeTool(BaseTool):
    name: str = "kg_search_knowledge"
    description: str = ("Semantic search over app/CC descriptions "
                        "('apps supporting risk', 'tools for audit').")
    args_schema: Type[BaseModel] = _SearchKnowledge
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self, query: str, entity_type: str = "", top_k: int = 5) -> str:
        inputs: dict = {"query": query, "top_k": top_k}
        if entity_type:
            inputs["entity_type"] = entity_type
        return _result(self.cap, "kg_search_knowledge", inputs)

    async def _arun(self, query: str, entity_type: str = "", top_k: int = 5) -> str:
        return self._run(query, entity_type, top_k)


class ExecuteSqlTool(BaseTool):
    name: str = "execute_sql"
    description: str = (
        "Run a read-only SQL SELECT against DuckDB cost analytics. "
        "Use for all cost, spend, trend, and usage questions. "
        "Always apply attribution rule (user_app_count CTE) for app/CC/LOB roll-ups."
    )
    args_schema: Type[BaseModel] = _SqlQuery
    cap: Any

    class Config:
        arbitrary_types_allowed = True

    def _run(self, sql: str, description: str = "") -> str:
        return _result(self.cap, "execute_sql", {"sql": sql, "description": description})

    async def _arun(self, sql: str, description: str = "") -> str:
        return self._run(sql, description)


# ── Builder ───────────────────────────────────────────────────────────────────

def build_kg_tools(cap) -> list[BaseTool]:
    return [
        KGGetStatsTool(cap=cap),
        KGGetAllLobsTool(cap=cap),
        KGGetCostCentersForLobTool(cap=cap),
        KGGetAppsForLobTool(cap=cap),
        KGGetUserAppsTool(cap=cap),
        KGSearchApplicationTool(cap=cap),
        KGRunCypherTool(cap=cap),
        KGDescribeEntityTool(cap=cap),
        KGSearchKnowledgeTool(cap=cap),
        ExecuteSqlTool(cap=cap),
    ]
