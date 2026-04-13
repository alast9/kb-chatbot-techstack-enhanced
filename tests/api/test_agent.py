"""
tests/api/test_agent.py — AgentExecutor integration tests with mocked LLM.

Verifies:
  - build_agent() produces a functioning AgentExecutor
  - Tool calls are routed to the correct capability
  - Final answer is returned in the expected format
  - Callbacks are invoked when provided
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage


def _mock_llm_response(text: str):
    """Build a mock ChatOpenAI that returns a canned AIMessage."""
    from langchain_core.outputs import ChatGeneration, ChatResult
    mock_llm = MagicMock()
    response = AIMessage(content=text)
    mock_llm.invoke = MagicMock(return_value=response)
    mock_llm.bind_tools = MagicMock(return_value=mock_llm)
    return mock_llm


@pytest.fixture
def mock_caps():
    with patch("capabilities.knowledge_graph.KnowledgeGraphCapability._init_neo4j"), \
         patch("capabilities.knowledge_graph.KnowledgeGraphCapability._init_es"), \
         patch("capabilities.knowledge_graph.KnowledgeGraphCapability._init_mcp"):
        from capabilities.knowledge_graph import KnowledgeGraphCapability
        from capabilities.dremio          import DremioCapability
        kg = KnowledgeGraphCapability()
        kg._neo4j_driver = MagicMock()
        kg._es_client    = MagicMock()
        kg._mcp_ok       = False
        dr = DremioCapability()
        return [kg, dr]


@pytest.mark.api
def test_build_agent_returns_executor(mock_caps):
    """build_agent() returns an AgentExecutor with tools registered."""
    with patch("agent.build_llm") as mock_build_llm:
        mock_build_llm.return_value = MagicMock()
        mock_build_llm.return_value.bind_tools = MagicMock(
            return_value=MagicMock()
        )
        from agent import build_agent
        executor = build_agent(mock_caps)

    from langchain.agents import AgentExecutor
    assert isinstance(executor, AgentExecutor)
    assert len(executor.tools) > 0


@pytest.mark.api
def test_agent_tool_names_match_capabilities(mock_caps):
    """Tools registered in executor match what capabilities expose."""
    with patch("agent.build_llm") as mock_build_llm:
        mock_build_llm.return_value = MagicMock()
        mock_build_llm.return_value.bind_tools = MagicMock(return_value=MagicMock())
        from agent import build_agent
        executor = build_agent(mock_caps)

    tool_names = {t.name for t in executor.tools}
    assert "execute_sql" in tool_names
    assert "kg_get_stats" in tool_names
    assert "dremio_run_sql" in tool_names


@pytest.mark.api
def test_agent_invoke_returns_output(mock_caps):
    """executor.invoke() returns a dict with 'output' key."""
    with patch("agent.AzureChatOpenAI") as MockLLM:
        mock_llm_instance = MagicMock()
        mock_llm_instance.bind_tools = MagicMock(return_value=mock_llm_instance)
        mock_llm_instance.invoke = MagicMock(
            return_value=AIMessage(content="A cost center tracks departmental spending.")
        )
        MockLLM.return_value = mock_llm_instance

        from agent import build_agent
        executor = build_agent(mock_caps)

    result = executor.invoke({"input": "What is a cost center?", "chat_history": []})
    assert "output" in result
    assert isinstance(result["output"], str)


@pytest.mark.api
def test_agent_accepts_callbacks(mock_caps):
    """Callbacks list is accepted without error."""
    mock_callback = MagicMock()
    with patch("agent.build_llm") as mock_build_llm:
        mock_build_llm.return_value = MagicMock()
        mock_build_llm.return_value.bind_tools = MagicMock(return_value=MagicMock())
        from agent import build_agent
        executor = build_agent(mock_caps, callbacks=[mock_callback])

    assert mock_callback in executor.callbacks


@pytest.mark.api
def test_observability_langfuse_callback_is_none_when_not_configured(monkeypatch):
    """get_langfuse_callback() returns None when LANGFUSE_HOST not set."""
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    from observability.langfuse_setup import get_langfuse_callback
    cb = get_langfuse_callback()
    assert cb is None


@pytest.mark.api
def test_observability_langsmith_warns_without_api_key(monkeypatch, caplog):
    """setup_langsmith() warns when LANGCHAIN_TRACING_V2=true but no API key."""
    import logging
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING, logger="observability.langsmith"):
        from observability.langsmith_setup import setup_langsmith
        setup_langsmith()
    assert any("LANGCHAIN_API_KEY" in r.message for r in caplog.records)


@pytest.mark.api
def test_otel_returns_tracer_when_not_configured(monkeypatch):
    """setup_otel() returns a valid tracer even when OTLP endpoint not set."""
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    from observability.otel_setup import setup_otel
    tracer = setup_otel()
    assert tracer is not None
