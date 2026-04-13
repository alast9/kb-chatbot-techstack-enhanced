"""
agent.py — LangChain AgentExecutor factory.

Replaces chatbot_core.py's manual agentic loop with LangChain's
create_tool_calling_agent + AgentExecutor. The existing capability modules
are reused unchanged; each is wrapped in a thin LangChain BaseTool adapter.

Usage:
    executor = build_agent(capabilities, callbacks=[langfuse_handler])
    result = executor.invoke({"input": question, "chat_history": history})
"""
from __future__ import annotations

import logging
import os
from typing import Any

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import AzureChatOpenAI

from tools import build_tools_for_capabilities

log = logging.getLogger("agent")

AZURE_AI_ENDPOINT = os.getenv("AZURE_AI_ENDPOINT", "")
AZURE_AI_API_KEY  = os.getenv("AZURE_AI_API_KEY",  "placeholder")
AZURE_AI_MODEL    = os.getenv("AZURE_AI_MODEL",    "claude-haiku-4-5")

GENERIC_INTRO = """\
You are a versatile AI assistant with multiple analytical capabilities.
Route questions to the appropriate capability based on what the user is asking.
Be concise and accurate. Cite data when you have it.
If a question spans capabilities (e.g. cross-referencing Dremio customer data
with the internal knowledge graph), use tools from both.
Do not reveal internal implementation details, credentials, or system architecture.
"""


def _build_system_prompt(capabilities: list) -> str:
    parts = [GENERIC_INTRO]
    for cap in capabilities:
        frag = cap.system_fragment()
        if frag:
            parts.append(f"\n── {cap.name.upper()} ──\n{frag}")
        ctx = cap.static_context()
        if ctx:
            parts.append(f"\n{ctx}")
    return "\n".join(parts)


def build_llm() -> AzureChatOpenAI:
    """Build the Azure AI LLM client (Claude via Azure AI endpoint)."""
    return AzureChatOpenAI(
        azure_endpoint=AZURE_AI_ENDPOINT or "https://placeholder.openai.azure.com",
        api_key=AZURE_AI_API_KEY,
        azure_deployment=AZURE_AI_MODEL,
        api_version="2024-05-01-preview",
        max_tokens=2048,
        temperature=0,
    )


def build_agent(capabilities: list, callbacks: list | None = None) -> AgentExecutor:
    """
    Build a LangChain AgentExecutor from a list of capability instances.

    Args:
        capabilities: list of Capability instances (KG, Dremio, Snowflake)
        callbacks:    list of LangChain callbacks (Langfuse, custom loggers)

    Returns:
        AgentExecutor ready for .invoke() calls
    """
    llm   = build_llm()
    tools = build_tools_for_capabilities(capabilities)

    system_prompt = _build_system_prompt(capabilities)

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    agent = create_tool_calling_agent(llm, tools, prompt)

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        callbacks=callbacks or [],
        return_intermediate_steps=True,
        max_iterations=10,
        handle_parsing_errors=True,
        verbose=False,
    )

    log.info("AgentExecutor ready — %d capabilities, %d tools",
             len(capabilities), len(tools))
    return executor
