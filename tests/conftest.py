"""
tests/conftest.py — Shared pytest fixtures for kb-chatbot-techstack-enhanced.
"""
from __future__ import annotations

import base64
import json
import time
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ── JWT / Entra ID helpers ────────────────────────────────────────────────────

def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


@pytest.fixture
def mock_entra_token() -> str:
    """Unsigned JWT with realistic Entra ID claims."""
    header  = _b64url(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
    payload = _b64url(json.dumps({
        "oid":               "test-user-oid-001",
        "upn":               "testuser@contoso.com",
        "name":              "Test User",
        "preferred_username": "testuser@contoso.com",
        "exp":               int(time.time()) + 3600,
        "iat":               int(time.time()),
    }).encode())
    return f"{header}.{payload}.fakesig"


# ── Capability mocks ──────────────────────────────────────────────────────────

@pytest.fixture
def mock_kg_capability():
    cap = MagicMock()
    cap.name = "knowledge_graph"
    cap.handle_tool.return_value = {"result": "mocked KG response"}
    cap.is_available.return_value = True
    return cap


@pytest.fixture
def mock_dremio_capability():
    cap = MagicMock()
    cap.name = "dremio"
    cap.handle_tool.return_value = {"result": [{"count": 4800000}]}
    cap.is_available.return_value = True
    return cap


@pytest.fixture
def mock_snowflake_capability():
    cap = MagicMock()
    cap.name = "snowflake"
    cap.handle_tool.return_value = {"result": [{"CUSTOMER_COUNT": 100}]}
    cap.is_available.return_value = True
    return cap


@pytest.fixture
def all_mock_capabilities(mock_kg_capability, mock_dremio_capability, mock_snowflake_capability):
    return [mock_kg_capability, mock_dremio_capability, mock_snowflake_capability]


# ── LangChain / AgentExecutor mock ───────────────────────────────────────────

@pytest.fixture
def mock_agent_executor():
    executor = MagicMock()
    executor.invoke.return_value = {
        "output": "This is a mocked agent response.",
        "intermediate_steps": [],
    }
    return executor


# ── Langfuse mock ─────────────────────────────────────────────────────────────

@pytest.fixture
def mock_langfuse_callback():
    cb = MagicMock()
    cb.trace_id = str(uuid.uuid4())
    return cb


# ── OpenTelemetry mock ────────────────────────────────────────────────────────

@pytest.fixture
def mock_tracer():
    tracer = MagicMock()
    span   = MagicMock()
    span.__enter__ = MagicMock(return_value=span)
    span.__exit__  = MagicMock(return_value=False)
    tracer.start_as_current_span.return_value = span
    return tracer
