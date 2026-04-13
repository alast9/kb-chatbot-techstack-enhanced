"""
app.py — Streamlit Conversational Analytics App.

Replaces FastAPI + WebSocket with Streamlit's native chat UI.

Auth:
  Production  — Azure Container Apps EasyAuth injects X-MS-CLIENT-PRINCIPAL
                header. The app reads identity from it; no PKCE code needed.
  Local dev   — Set MOCK_USER / MOCK_EMAIL env vars to bypass EasyAuth.

Data tokens (Snowflake, Dremio):
  EasyAuth token store injects X-MS-TOKEN-AAD-REFRESH-TOKEN.
  The app silently exchanges it for Snowflake and Dremio scoped tokens at
  session start using the same exchange functions from auth/oidc.py.

Observability (all additive — app works if any are offline):
  - LangSmith: zero-code via LANGCHAIN_TRACING_V2=true
  - Langfuse:  CallbackHandler injected per-session; user feedback via st.feedback
  - OTel:      BatchSpanProcessor wraps each chat turn as a root span
"""
from __future__ import annotations

import base64
import json
import logging
import os
import uuid
from typing import Any

import streamlit as st

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("app")

# ── Observability bootstrap (called once per process, not per Streamlit rerun) ─

@st.cache_resource
def _init_observability():
    from observability.langsmith_setup import setup_langsmith
    from observability.otel_setup      import setup_otel
    setup_langsmith()
    tracer = setup_otel()
    return tracer


@st.cache_resource
def _init_capabilities():
    """Build capability instances once per process (shared across sessions)."""
    from capabilities.knowledge_graph import KnowledgeGraphCapability
    from capabilities.dremio          import DremioCapability
    from capabilities.snowflake       import SnowflakeCapability

    caps = []
    for cls in [KnowledgeGraphCapability, DremioCapability, SnowflakeCapability]:
        try:
            caps.append(cls())
            log.info("Capability loaded: %s", cls.__name__)
        except Exception as e:
            log.warning("Capability %s failed to init: %s", cls.__name__, e)
    return caps


# ── Identity helpers ──────────────────────────────────────────────────────────

def _get_user() -> dict:
    """
    Read user identity from Azure EasyAuth header (production) or
    MOCK_USER / MOCK_EMAIL env vars (local dev).
    """
    # Try EasyAuth header
    try:
        principal = st.context.headers.get("X-MS-CLIENT-PRINCIPAL", "")
        if principal:
            # EasyAuth injects base64-encoded JSON with a "claims" array
            padding = "=" * (-len(principal) % 4)
            claims_doc = json.loads(base64.b64decode(principal + padding))
            claim_map = {c["typ"]: c["val"] for c in claims_doc.get("claims", [])}
            return {
                "name":    claim_map.get("name", ""),
                "email":   claim_map.get(
                    "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress",
                    claim_map.get("preferred_username", ""),
                ),
                "user_id": claim_map.get(
                    "http://schemas.microsoft.com/identity/claims/objectidentifier", ""
                ),
            }
    except Exception:
        pass

    # Local dev fallback
    return {
        "name":    os.getenv("MOCK_USER",  "Dev User"),
        "email":   os.getenv("MOCK_EMAIL", "dev@localhost"),
        "user_id": os.getenv("MOCK_USER_ID", "local-dev"),
    }


def _get_refresh_token() -> str:
    """Read Entra ID refresh token injected by EasyAuth token store."""
    try:
        return st.context.headers.get("X-MS-TOKEN-AAD-REFRESH-TOKEN", "")
    except Exception:
        return ""


def _exchange_data_tokens(refresh_token: str, caps: list) -> None:
    """
    Silently exchange the Entra ID refresh token for Snowflake and Dremio tokens
    and inject them into the appropriate capability instances.
    """
    if not refresh_token:
        return
    try:
        from auth.oidc import exchange_snowflake_token, exchange_dremio_entra_token
        sf_token, sf_exp = exchange_snowflake_token(refresh_token)
        dr_token, dr_exp = exchange_dremio_entra_token(refresh_token)

        for cap in caps:
            if cap.name == "snowflake" and sf_token:
                cap.set_snowflake_token(sf_token, sf_exp)
                log.info("Snowflake SSO token injected")
            if cap.name == "dremio" and dr_token:
                cap.set_dremio_token(dr_token, dr_exp)
                log.info("Dremio Entra token injected")
    except Exception as e:
        log.warning("Data token exchange failed: %s — using PAT fallback", e)


# ── Session helpers ───────────────────────────────────────────────────────────

def _init_session(caps: list) -> None:
    """Initialise st.session_state on first load."""
    if "session_id" not in st.session_state:
        st.session_state.session_id   = str(uuid.uuid4())
        st.session_state.messages     = []   # list of {"role": ..., "content": ...}
        st.session_state.user         = _get_user()
        st.session_state.lf_trace_id  = None  # set after each agent invocation
        st.session_state.agent        = None   # built lazily (after token exchange)

        # Exchange data tokens on first load
        refresh_token = _get_refresh_token()
        _exchange_data_tokens(refresh_token, caps)

        # Build Langfuse callback (one per session)
        from observability.langfuse_setup import get_langfuse_callback
        st.session_state.lf_callback = get_langfuse_callback()


def _get_agent(caps: list):
    """Lazily build and cache the AgentExecutor in session state."""
    if st.session_state.agent is None:
        from agent import build_agent
        callbacks = []
        if st.session_state.lf_callback:
            callbacks.append(st.session_state.lf_callback)
        st.session_state.agent = build_agent(caps, callbacks=callbacks)
    return st.session_state.agent


def _reset_session(caps: list) -> None:
    """Start a new conversation (preserves user identity)."""
    user = st.session_state.get("user", _get_user())
    lf   = st.session_state.get("lf_callback")
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state.session_id  = str(uuid.uuid4())
    st.session_state.messages    = []
    st.session_state.user        = user
    st.session_state.lf_callback = lf
    st.session_state.lf_trace_id = None
    st.session_state.agent       = None


# ── UI ────────────────────────────────────────────────────────────────────────

def _render_sidebar(caps: list, user: dict) -> None:
    with st.sidebar:
        st.markdown(f"### {user.get('name', 'User')}")
        st.caption(user.get("email", ""))
        st.divider()

        st.markdown("**Capabilities**")
        for cap in caps:
            ok, msg = cap.startup_check()
            icon = "🟢" if ok else "🔴"
            st.markdown(f"{icon} **{cap.name}**")
            st.caption(msg)

        st.divider()

        # Observability status
        st.markdown("**Observability**")
        ls_on  = os.getenv("LANGCHAIN_TRACING_V2") == "true"
        lf_on  = bool(os.getenv("LANGFUSE_HOST"))
        ot_on  = bool(os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"))
        st.markdown(f"{'🟢' if ls_on else '⚪'} LangSmith")
        st.markdown(f"{'🟢' if lf_on else '⚪'} Langfuse")
        st.markdown(f"{'🟢' if ot_on else '⚪'} OpenTelemetry")

        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            if st.button("+ New", use_container_width=True):
                _reset_session(caps)
                st.rerun()
        with col2:
            st.caption(f"Session:\n`{st.session_state.session_id[:8]}…`")

        st.divider()
        st.caption("⚠️ Demo — all data is synthetic.")


HINT_CHIPS = [
    "Top 3 expensive cost centers in March",
    "Top 5 customers by revenue in Dremio",
    "What does the Loan Origination System do?",
    "Monthly revenue trend in 2026",
    "Which apps support delinquency management?",
    "Membership tier distribution of customers",
]


def _render_hints() -> str | None:
    """Render clickable hint chips. Returns the selected question or None."""
    if st.session_state.messages:
        return None
    st.markdown("**Try asking:**")
    cols = st.columns(3)
    for i, chip in enumerate(HINT_CHIPS):
        with cols[i % 3]:
            if st.button(chip, key=f"chip_{i}", use_container_width=True):
                return chip
    return None


def _render_messages() -> None:
    """Render the full conversation history."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tool_steps"):
                with st.expander("Tool calls", expanded=False):
                    for step in msg["tool_steps"]:
                        st.code(f"✓ {step['tool']} → {str(step['output'])[:200]}")
            if msg.get("usage"):
                u = msg["usage"]
                st.caption(
                    f"{u.get('input_tokens', 0)} input  "
                    f"({u.get('cached_tokens', 0)} cached ↓)  "
                    f"{u.get('output_tokens', 0)} output"
                )


def _invoke_agent(question: str, caps: list, tracer) -> None:
    """Run one agent turn and append result to session messages."""
    st.session_state.messages.append({"role": "user", "content": question})

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]

    agent = _get_agent(caps)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            span_name = "chat_turn"
            with tracer.start_as_current_span(span_name) as span:
                span.set_attribute("user.id", st.session_state.user.get("user_id", ""))
                span.set_attribute("session.id", st.session_state.session_id)
                try:
                    result = agent.invoke(
                        {"input": question, "chat_history": history},
                    )
                except Exception as e:
                    result = {"output": f"⚠️ Error: {e}", "intermediate_steps": []}
                    span.record_exception(e)

    answer = result.get("output", "")
    steps  = [
        {"tool": s[0].tool, "output": s[1]}
        for s in result.get("intermediate_steps", [])
    ]

    # Extract trace ID from Langfuse callback if available
    lf_trace_id = None
    lf = st.session_state.lf_callback
    if lf and hasattr(lf, "get_trace_id"):
        try:
            lf_trace_id = lf.get_trace_id()
        except Exception:
            pass
    st.session_state.lf_trace_id = lf_trace_id

    msg_record = {
        "role":        "assistant",
        "content":     answer,
        "tool_steps":  steps,
        "lf_trace_id": lf_trace_id,
    }
    st.session_state.messages.append(msg_record)

    # Render answer + tool traces
    st.markdown(answer)
    if steps:
        with st.expander("Tool calls", expanded=False):
            for step in steps:
                st.code(f"✓ {step['tool']} → {str(step['output'])[:200]}")

    # User feedback (thumbs up/down → Langfuse score)
    if lf_trace_id:
        feedback = st.feedback("thumbs", key=f"fb_{len(st.session_state.messages)}")
        if feedback is not None:
            from observability.langfuse_setup import score_user_feedback
            score_user_feedback(lf_trace_id, float(feedback))


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="Knowledge Graph Chatbot",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    tracer = _init_observability()
    caps   = _init_capabilities()
    _init_session(caps)

    user = st.session_state.user
    _render_sidebar(caps, user)

    st.title("Knowledge Graph Chatbot")
    st.caption("Ask questions across cost analytics, Snowflake, and Dremio — no SQL required.")

    # Hint chips (shown on fresh session)
    chip_question = _render_hints()

    # Render message history
    _render_messages()

    # Chat input
    question = st.chat_input("Ask a question…") or chip_question
    if question:
        _invoke_agent(question, caps, tracer)
        st.rerun()


if __name__ == "__main__":
    main()
