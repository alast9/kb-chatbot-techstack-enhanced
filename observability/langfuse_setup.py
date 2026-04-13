"""
observability/langfuse_setup.py — Langfuse self-hosted observability.

Provides:
  get_langfuse_callback()  — CallbackHandler for AgentExecutor (per-session)
  get_langfuse_client()    — Low-level Langfuse client for scoring user feedback
  flush_langfuse()         — Force-flush pending events at shutdown

The Langfuse server is self-hosted on Azure Container Apps (see infrastructure/langfuse/).
The chatbot app works correctly even when Langfuse is unreachable — all setup
is wrapped in try/except with graceful no-op fallback.

Required env vars (all optional — omit to disable Langfuse):
  LANGFUSE_HOST        e.g. https://langfuse.internal.example.com
  LANGFUSE_PUBLIC_KEY  pk-lf-...
  LANGFUSE_SECRET_KEY  sk-lf-...
"""
from __future__ import annotations

import logging
import os
from typing import Any

log = logging.getLogger("observability.langfuse")

_langfuse_client: Any = None


def _is_configured() -> bool:
    return bool(os.getenv("LANGFUSE_HOST") and
                os.getenv("LANGFUSE_PUBLIC_KEY") and
                os.getenv("LANGFUSE_SECRET_KEY"))


def get_langfuse_callback():
    """
    Return a Langfuse CallbackHandler for injection into AgentExecutor.
    Returns None if Langfuse is not configured or unreachable.
    """
    if not _is_configured():
        return None
    try:
        from langfuse.callback import CallbackHandler
        handler = CallbackHandler(
            public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
            secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
            host=os.getenv("LANGFUSE_HOST"),
        )
        log.info("Langfuse callback ready (host=%s)", os.getenv("LANGFUSE_HOST"))
        return handler
    except Exception as e:
        log.warning("Langfuse callback unavailable: %s — continuing without it", e)
        return None


def get_langfuse_client():
    """
    Return the raw Langfuse client for scoring user feedback.
    Returns None if not configured.
    """
    global _langfuse_client
    if _langfuse_client is not None:
        return _langfuse_client
    if not _is_configured():
        return None
    try:
        from langfuse import Langfuse
        _langfuse_client = Langfuse(
            public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
            secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
            host=os.getenv("LANGFUSE_HOST"),
        )
        return _langfuse_client
    except Exception as e:
        log.warning("Langfuse client unavailable: %s", e)
        return None


def score_user_feedback(trace_id: str, score: float, comment: str = "") -> None:
    """Push a user feedback score (thumbs up=1 / thumbs down=0) to Langfuse."""
    client = get_langfuse_client()
    if not client or not trace_id:
        return
    try:
        client.score(
            trace_id=trace_id,
            name="user_feedback",
            value=score,
            comment=comment or None,
        )
    except Exception as e:
        log.warning("Langfuse score failed: %s", e)


def flush_langfuse() -> None:
    """Flush pending Langfuse events. Call at app shutdown."""
    client = get_langfuse_client()
    if client:
        try:
            client.flush()
        except Exception:
            pass
