"""
tests/unit/test_tools.py — Unit tests for LangChain tool wrappers.

Verifies that:
  - Each tool's name and description match the capability's tool spec
  - _run() delegates to cap.handle_tool() with correct arguments
  - build_tools_for_capabilities() returns the right count per capability
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest


@pytest.mark.unit
class TestKGToolWrappers:

    def _make_kg_cap(self):
        with patch("capabilities.knowledge_graph.KnowledgeGraphCapability._init_neo4j"), \
             patch("capabilities.knowledge_graph.KnowledgeGraphCapability._init_es"), \
             patch("capabilities.knowledge_graph.KnowledgeGraphCapability._init_mcp"):
            from capabilities.knowledge_graph import KnowledgeGraphCapability
            cap = KnowledgeGraphCapability()
            cap._neo4j_driver = MagicMock()
            cap._es_client    = MagicMock()
            cap._mcp_ok       = False
            return cap

    def test_build_kg_tools_count(self):
        """build_kg_tools returns 10 tools."""
        from tools.kg_tools import build_kg_tools
        cap = self._make_kg_cap()
        tools = build_kg_tools(cap)
        assert len(tools) == 10

    def test_kg_get_stats_tool_name(self):
        from tools.kg_tools import KGGetStatsTool
        cap = self._make_kg_cap()
        cap.handle_tool = MagicMock(return_value={"users": 5})
        tool = KGGetStatsTool(cap=cap)
        assert tool.name == "kg_get_stats"
        result = tool._run()
        cap.handle_tool.assert_called_once_with("kg_get_stats", {})
        assert "users" in result

    def test_execute_sql_tool_delegates(self):
        from tools.kg_tools import ExecuteSqlTool
        cap = self._make_kg_cap()
        cap.handle_tool = MagicMock(return_value={"rows": [], "row_count": 0})
        tool = ExecuteSqlTool(cap=cap)
        result = tool._run(sql="SELECT 1", description="test")
        cap.handle_tool.assert_called_once_with("execute_sql",
                                                 {"sql": "SELECT 1", "description": "test"})

    def test_kg_describe_entity_passes_entity_type(self):
        from tools.kg_tools import KGDescribeEntityTool
        cap = self._make_kg_cap()
        cap.handle_tool = MagicMock(return_value={"found": False})
        tool = KGDescribeEntityTool(cap=cap)
        tool._run(name="Equity Risk Engine", entity_type="application")
        cap.handle_tool.assert_called_once_with(
            "kg_describe_entity",
            {"name": "Equity Risk Engine", "entity_type": "application"},
        )


@pytest.mark.unit
class TestDremioToolWrapper:

    def test_dremio_tool_name(self):
        from tools.dremio_tools import DremioRunSqlTool
        cap = MagicMock()
        cap.handle_tool = MagicMock(return_value={"rows": [], "row_count": 0})
        tool = DremioRunSqlTool(cap=cap)
        assert tool.name == "dremio_run_sql"

    def test_dremio_run_sql_delegates(self):
        from tools.dremio_tools import DremioRunSqlTool
        cap = MagicMock()
        cap.handle_tool = MagicMock(return_value={"rows": [["Alice", 1]], "row_count": 1})
        tool = DremioRunSqlTool(cap=cap)
        result = tool._run(sql='SELECT * FROM "customer"', description="top customer")
        cap.handle_tool.assert_called_once_with(
            "dremio_run_sql",
            {"sql": 'SELECT * FROM "customer"', "description": "top customer"},
        )
        parsed = json.loads(result)
        assert parsed["row_count"] == 1

    def test_build_dremio_tools_count(self):
        from tools.dremio_tools import build_dremio_tools
        cap = MagicMock()
        tools = build_dremio_tools(cap)
        assert len(tools) == 1


@pytest.mark.unit
class TestSnowflakeToolWrapper:

    def test_snowflake_tools_count(self):
        from tools.snowflake_tools import build_snowflake_tools
        cap = MagicMock()
        tools = build_snowflake_tools(cap)
        assert len(tools) == 2

    def test_snowflake_run_sql_tool_name(self):
        from tools.snowflake_tools import SnowflakeRunSqlTool
        cap = MagicMock()
        tool = SnowflakeRunSqlTool(cap=cap)
        assert tool.name == "snowflake_run_sql"


@pytest.mark.unit
class TestBuildToolsForCapabilities:

    def test_all_capabilities_total_tool_count(self):
        """KG(10) + Dremio(1) + Snowflake(2) = 13 tools total."""
        with patch("capabilities.knowledge_graph.KnowledgeGraphCapability._init_neo4j"), \
             patch("capabilities.knowledge_graph.KnowledgeGraphCapability._init_es"), \
             patch("capabilities.knowledge_graph.KnowledgeGraphCapability._init_mcp"):
            from capabilities.knowledge_graph import KnowledgeGraphCapability
            from capabilities.dremio          import DremioCapability
            from capabilities.snowflake       import SnowflakeCapability
            from tools import build_tools_for_capabilities

            kg  = KnowledgeGraphCapability()
            dr  = DremioCapability()
            sf  = SnowflakeCapability()

            tools = build_tools_for_capabilities([kg, dr, sf])
            assert len(tools) == 13

    def test_unknown_capability_skipped(self):
        """An unknown capability name produces zero tools (no crash)."""
        from tools import build_tools_for_capabilities
        cap = MagicMock()
        cap.name = "unknown_system"
        tools = build_tools_for_capabilities([cap])
        assert tools == []
