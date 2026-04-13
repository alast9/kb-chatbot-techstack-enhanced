"""
observability/langsmith_setup.py — LangSmith tracing setup.

LangSmith is zero-code: set LANGCHAIN_TRACING_V2=true and LANGCHAIN_API_KEY.
LangChain's AgentExecutor autodiscovers them. This module validates the env
vars at startup and warns if misconfigured.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("observability.langsmith")


def setup_langsmith() -> None:
    """Validate LangSmith env vars and log status. No-op if not configured."""
    if os.getenv("LANGCHAIN_TRACING_V2") != "true":
        log.info("LangSmith tracing disabled (set LANGCHAIN_TRACING_V2=true to enable)")
        return

    if not os.getenv("LANGCHAIN_API_KEY"):
        log.warning(
            "LANGCHAIN_TRACING_V2=true but LANGCHAIN_API_KEY not set — "
            "traces will be silently dropped by LangChain"
        )
        return

    project = os.getenv("LANGCHAIN_PROJECT", "kb-chatbot")
    log.info("LangSmith tracing enabled (project=%s)", project)
