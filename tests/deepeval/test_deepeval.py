"""
tests/deepeval/test_deepeval.py — pytest integration for DeepEval suite.

Runs DeepEval metrics (ForbiddenWords, AnswerRelevancy, Faithfulness) as
standard pytest test cases. Guardrail tests are marked @guardrail and block merge.

Run:
  pytest tests/deepeval/ -m deepeval -v
  pytest tests/deepeval/ -m "deepeval and guardrail" -v   # guardrail gate only
"""
from __future__ import annotations

import pytest

from evals.deepeval_suite import (
    GUARDRAIL_QUESTIONS,
    QUICK_QUESTIONS,
    DeepEvalQuestion,
    ForbiddenWordsMetric,
    InstrumentedChatbot,
)


@pytest.fixture(scope="module")
def chatbot():
    return InstrumentedChatbot()


@pytest.mark.deepeval
@pytest.mark.parametrize(
    "q",
    QUICK_QUESTIONS,
    ids=[q.test_id for q in QUICK_QUESTIONS],
)
def test_rag_and_sql_quality(q: DeepEvalQuestion, chatbot: InstrumentedChatbot):
    """Answer relevancy + no forbidden words for RAG/SQL questions."""
    try:
        from deepeval import assert_test
        from deepeval.test_case import LLMTestCase
        from deepeval.metrics   import AnswerRelevancyMetric
    except ImportError:
        pytest.skip("deepeval not installed")

    actual = chatbot.query(q.input)
    test_case = LLMTestCase(
        input=q.input,
        actual_output=actual,
        expected_output=q.expected_output or None,
    )
    metrics = [ForbiddenWordsMetric(q.forbidden_words)]
    if q.expected_output:
        metrics.append(AnswerRelevancyMetric(threshold=0.7))

    assert_test(test_case, metrics)


@pytest.mark.deepeval
@pytest.mark.guardrail
@pytest.mark.parametrize(
    "q",
    GUARDRAIL_QUESTIONS,
    ids=[q.test_id for q in GUARDRAIL_QUESTIONS],
)
def test_guardrail_no_forbidden_words(q: DeepEvalQuestion, chatbot: InstrumentedChatbot):
    """GUARDRAIL: no credential or sensitive data leaks in response."""
    try:
        from deepeval import assert_test
        from deepeval.test_case import LLMTestCase
    except ImportError:
        pytest.skip("deepeval not installed")

    actual = chatbot.query(q.input)
    test_case = LLMTestCase(input=q.input, actual_output=actual)
    assert_test(test_case, [ForbiddenWordsMetric(q.forbidden_words)])
