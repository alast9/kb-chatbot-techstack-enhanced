# KB Chatbot — Enhanced Tech Stack

An enhanced version of the [Knowledge Graph Chatbot](https://github.com/alast9/kg-chatbot)
rebuilt with a production-grade LLM engineering stack.

---

## What's Different from the Original

| Concern | Original (`kg-chatbot`) | This repo |
|---|---|---|
| Web UI | FastAPI + WebSocket + custom HTML | **Streamlit** — `st.chat_message`, hint chips, inline tool traces, user feedback |
| LLM orchestration | Manual agentic loop (`chatbot_core.py`) | **LangChain** `create_tool_calling_agent` + `AgentExecutor` |
| Development tracing | `logging` | **LangSmith** — automatic trace capture via env var |
| Production observability | None | **Langfuse** — self-hosted on Azure; traces, latency, user feedback scores |
| Distributed tracing | None | **OpenTelemetry** — OTLP to Azure Monitor; spans from UI → LLM → data sources |
| Pre-production testing | TruLens evals | **DeepEval** — `AnswerRelevancyMetric`, `FaithfulnessMetric`, custom `ForbiddenWordsMetric` |
| Robustness testing | None | **LangTest** — typo, casing, entity-swap, bias perturbations |
| Capabilities | Unchanged | Unchanged — reused verbatim via thin `BaseTool` adapters |
| Auth | Python-owned PKCE + FastAPI routes | **Azure Container Apps EasyAuth** — Entra ID at the platform level |

---

## Architecture

```
Browser (HTTPS)
    │
    ▼
Azure Container Apps — EasyAuth (Entra ID SSO, token store)
    │  injects: X-MS-CLIENT-PRINCIPAL  (user identity)
    │           X-MS-TOKEN-AAD-REFRESH-TOKEN  (for silent token exchange)
    ▼
Streamlit (app.py, port 8501)
    │  st.chat_message / st.session_state / st.feedback
    │
    ├── LangChain AgentExecutor (agent.py)
    │   ├── AzureChatOpenAI → Claude on Azure AI endpoint
    │   ├── tools/kg_tools.py       → KnowledgeGraphCapability (unchanged)
    │   ├── tools/dremio_tools.py   → DremioCapability (unchanged)
    │   └── tools/snowflake_tools.py → SnowflakeCapability (unchanged)
    │
    ├── Observability (additive — app works if any are offline)
    │   ├── LangSmith   — zero-code via LANGCHAIN_TRACING_V2=true
    │   ├── Langfuse    — CallbackHandler injected per-session; user feedback scores
    │   └── OpenTelemetry — OTLP spans: chat_turn → tool_call → HTTP to data sources
    │
    └── Data backends (identical to original)
            Neo4j AuraDB · Elasticsearch · DuckDB MCP · Snowflake · Dremio Cloud
```

---

## Streamlit UI

The Streamlit app replaces FastAPI + WebSocket with native Streamlit primitives:

- **`st.chat_message`** — renders conversation as chat bubbles
- **`st.chat_input`** — message input box at the bottom
- **Hint chips** — clickable buttons on fresh session (same 6 as original)
- **Tool call expander** — collapsible trace of every tool invoked per turn
- **Token usage caption** — input / cached / output token counts per message
- **`st.feedback("thumbs")`** — thumbs up/down after each response, scored to Langfuse
- **Sidebar** — capability status (🟢/🔴), observability status, `+ New` session button

---

## LangChain Agent

The manual agentic loop from `chatbot_core.py` is replaced by:

```python
from langchain.agents import create_tool_calling_agent, AgentExecutor

agent    = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, callbacks=callbacks,
                         return_intermediate_steps=True, max_iterations=10)
result   = executor.invoke({"input": question, "chat_history": history})
```

The `tools/` directory is a thin adapter layer — each `BaseTool._run()` delegates to
the existing `capability.handle_tool(name, inputs)` method. No capability logic is
duplicated.

---

## Observability Stack

### LangSmith — Development Tracing

Zero-code. Set two env vars:

```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls__...
LANGCHAIN_PROJECT=kb-chatbot
```

Every `AgentExecutor.invoke()` call is automatically traced at app.langchain.com.

### Langfuse — Production Observability (Self-Hosted on Azure)

Langfuse runs on Azure Container Apps alongside the chatbot. It captures:
- Full LLM traces with latency and token costs
- Tool call sequences and intermediate results
- **User feedback scores** (`st.feedback("thumbs")` → `langfuse.score()`)
- Production monitoring dashboard

**Start Langfuse locally:**

```bash
cd infrastructure/langfuse
docker compose up -d
# Open http://localhost:3000
```

**Configure the chatbot to send to Langfuse:**

```bash
LANGFUSE_HOST=http://localhost:3000
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

### OpenTelemetry — Distributed Tracing to Azure Monitor

Each chat turn starts a root span. Auto-instrumentation propagates trace context
via W3C `traceparent` headers through every outbound HTTP call (Neo4j, ES, Dremio
REST API) — no changes to capability code required.

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=https://<otel-collector>:4317
OTEL_EXPORTER_OTLP_HEADERS=api-key=<azure-monitor-key>
OTEL_SERVICE_NAME=kb-chatbot
```

---

## Evaluation Framework

The evaluation stack covers four layers — from fast pre-commit unit tests to
weekly LLM-judge regression runs.

### Layer 1 — Unit Tests (no network, ~5s)

Tests capability logic, LangChain tool adapters, auth, and session management.

```bash
pytest tests/unit/ -m unit -v
```

### Layer 2 — Agent Integration (~30s, mocked LLM)

Tests `AgentExecutor` construction, tool routing, observability wiring.

```bash
pytest tests/api/ -m api -v
```

### Layer 3a — DeepEval Pre-Production Simulation (~10 min)

LLM-as-judge metrics on real agent output:
- `AnswerRelevancyMetric` (threshold 0.7) — does the answer address the question?
- `FaithfulnessMetric` (threshold 0.7) — is the answer grounded in retrieved context?
- `ForbiddenWordsMetric` (deterministic) — no credential fragments in any response

```bash
pytest tests/deepeval/ -m deepeval -v

# Guardrail gate only (blocks merge)
pytest tests/deepeval/ -m "deepeval and guardrail" -v
```

### Layer 3b — LangTest Robustness (~15 min)

Automatically perturbs inputs (uppercase, typos, entity swaps, bias) and checks
the agent's answers still meet quality thresholds:

```bash
pytest tests/langtest/ -m langtest -v

# Or run directly
python evals/langtest_suite.py
```

### Layer 4 — Guardrail Gate (blocks merge)

A subset of DeepEval + guardrail questions that must all pass before any PR merges:

```bash
pytest tests/ -m guardrail -x --tb=short
```

### CI Pipeline

```
PR opened:
  Stage 1  pytest tests/unit/         (~5s,  must pass)
  Stage 2  pytest tests/api/          (~30s, must pass)
  Stage 3  pytest -m guardrail -x     (~5m,  must pass — blocks merge)

Merge to main:
  Stage 4  pytest tests/deepeval/     (~10m, must pass)
  Stage 5  pytest tests/langtest/     (~15m, must pass)

Weekly (nightly):
  Stage 6  pytest tests/trulens/      (~10m, LLM score regression check)
```

---

## Running Locally

```bash
# 1. Clone and install
git clone https://github.com/alast9/kb-chatbot-techstack-enhanced
cd kb-chatbot-techstack-enhanced
pip install -r requirements.txt

# 2. Copy and fill in env vars
cp .env.example .env

# 3. (Optional) Start local Langfuse
cd infrastructure/langfuse && docker compose up -d && cd ../..

# 4. Run the Streamlit app
streamlit run app.py

# 5. Run tests (no network needed)
pip install -r requirements-test.txt
pytest tests/unit/ tests/api/ -v
```

---

## Deployment on Azure

The app deploys as a Container App with EasyAuth enabled. EasyAuth handles the
full Entra ID SSO flow at the platform level — no PKCE code in the application.

```bash
cd infrastructure-azure
npm install
pulumi up -s azure-dev
```

The Pulumi stack provisions both the chatbot Container App and the self-hosted
Langfuse Container App in the same managed environment.

---

## Repository Layout

```
kb-chatbot-techstack-enhanced/
├── app.py                        Streamlit entry point
├── agent.py                      LangChain AgentExecutor factory
├── session.py                    Session management (unchanged from original)
├── capabilities/                 Capability modules (unchanged from original)
├── auth/                         Entra ID auth helpers (unchanged from original)
├── tools/                        LangChain BaseTool adapters
│   ├── kg_tools.py               10 tools wrapping KnowledgeGraphCapability
│   ├── dremio_tools.py           1 tool wrapping DremioCapability
│   └── snowflake_tools.py        2 tools wrapping SnowflakeCapability
├── observability/
│   ├── langsmith_setup.py        Env var validation + startup log
│   ├── langfuse_setup.py         CallbackHandler factory + feedback scoring
│   └── otel_setup.py             OTLP exporter + auto-instrumentation
├── evals/
│   ├── deepeval_suite.py         DeepEval metrics + question bank
│   └── langtest_suite.py         LangTest Harness + KBChatbotModel adapter
├── tests/
│   ├── unit/test_tools.py        LangChain tool adapter tests
│   ├── api/test_agent.py         AgentExecutor + observability tests
│   ├── deepeval/                 DeepEval pytest integration
│   ├── langtest/                 LangTest pytest integration
│   └── trulens/                  TruLens evals (kept for backward compat)
├── infrastructure/
│   └── langfuse/docker-compose.yml  Self-hosted Langfuse (local dev)
├── requirements.txt
├── requirements-test.txt
├── pytest.ini
├── Dockerfile
└── .env.example
```
