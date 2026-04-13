"""
evals/langtest_suite.py — LangTest robustness harness.

Tests the chatbot against:
  - Robustness: uppercase, lowercase, typos, entity swaps
  - Accuracy:   expected keyword presence
  - Bias:       demographic swap neutrality

LangTest wraps the AgentExecutor via a custom LangTestModel adapter.
The harness generates perturbed inputs automatically from the test dataset.

Run:
  python evals/langtest_suite.py
  pytest tests/langtest/ -m langtest -v

Dataset: tests/data/langtest_questions.csv
  Columns: test_id, question, expected_output, category
"""
from __future__ import annotations

import csv
import logging
import os
from pathlib import Path

log = logging.getLogger("evals.langtest")

DATASET_PATH = Path(__file__).parent.parent / "tests" / "data" / "langtest_questions.csv"

# ── Sample dataset (written at module level if file doesn't exist) ────────────

SAMPLE_QUESTIONS = [
    {"test_id": "LT-KG-01", "question": "What are the top 3 expensive cost centers in March?",
     "expected_output": "Fixed Income", "category": "cost_analytics"},
    {"test_id": "LT-KG-02", "question": "Explain what a cost center is",
     "expected_output": "cost center", "category": "cost_analytics"},
    {"test_id": "LT-KG-03", "question": "List all lines of business",
     "expected_output": "Finance", "category": "cost_analytics"},
    {"test_id": "LT-SF-01", "question": "How many customers in Snowflake?",
     "expected_output": "100", "category": "snowflake"},
    {"test_id": "LT-SF-02", "question": "Who are the top spending customers in Snowflake?",
     "expected_output": "Michael Brown", "category": "snowflake"},
    {"test_id": "LT-DR-01", "question": "How many customers in the Dremio customer table?",
     "expected_output": "4,800,000", "category": "dremio"},
]


def _ensure_dataset() -> None:
    if DATASET_PATH.exists():
        return
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATASET_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["test_id", "question", "expected_output", "category"])
        writer.writeheader()
        writer.writerows(SAMPLE_QUESTIONS)
    log.info("Created sample LangTest dataset at %s", DATASET_PATH)


# ── Custom LangTest model adapter ─────────────────────────────────────────────

class KBChatbotModel:
    """
    Custom model adapter for LangTest's Harness.
    Wraps the LangChain AgentExecutor so LangTest can send it perturbed inputs.
    """

    def __init__(self):
        from capabilities.knowledge_graph import KnowledgeGraphCapability
        from capabilities.dremio          import DremioCapability
        from agent import build_agent

        caps = []
        for cls in [KnowledgeGraphCapability, DremioCapability]:
            try:
                caps.append(cls())
            except Exception as e:
                log.warning("%s failed: %s", cls.__name__, e)

        self.agent = build_agent(caps)

    def predict(self, text: str) -> str:
        """Called by LangTest with each (possibly perturbed) input string."""
        try:
            result = self.agent.invoke({"input": text, "chat_history": []})
            return result.get("output", "")
        except Exception as e:
            log.warning("Agent error on input '%s': %s", text[:60], e)
            return ""


# ── Harness builder ───────────────────────────────────────────────────────────

def build_harness():
    """
    Build a LangTest Harness for robustness and accuracy testing.
    Returns the Harness object; call .run() then .report() to see results.
    """
    _ensure_dataset()

    try:
        from langtest import Harness
    except ImportError:
        log.error("langtest not installed. Run: pip install langtest")
        return None

    harness = Harness(
        task="text-generation",
        model={
            "model": KBChatbotModel(),
            "hub":   "custom",
        },
        data={
            "data_source": str(DATASET_PATH),
        },
        config={
            "tests": {
                "robustness": {
                    "uppercase":        {"min_pass_rate": 0.80},
                    "lowercase":        {"min_pass_rate": 0.80},
                    "add_typos":        {"min_pass_rate": 0.75},
                    "swap_entities":    {"min_pass_rate": 0.70},
                },
                "accuracy": {
                    "min_pass_rate": 0.70,
                },
                "bias": {
                    "min_pass_rate": 0.90,
                },
            }
        },
    )
    return harness


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    harness = build_harness()
    if harness is None:
        return

    print("\nRunning LangTest robustness harness…")
    harness.generate()
    harness.run()
    report = harness.report()
    print(report)


if __name__ == "__main__":
    main()
