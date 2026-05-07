"""Tests for RAGAS evaluation wrapper."""
from __future__ import annotations

import pytest

from src.evaluation.ragas_eval import RAGASEvaluator


def test_mock_scores_returned_without_api_key():
    """Without an API key, RAGASEvaluator should return mock scores."""
    evaluator = RAGASEvaluator(groq_api_key="")
    scores = evaluator.evaluate(
        questions=["What is ETL?"],
        answers=["ETL stands for Extract, Transform, Load."],
        contexts=[["ETL is a data integration pattern."]],
    )
    assert "faithfulness" in scores
    assert "answer_relevancy" in scores
    assert "context_precision" in scores
    assert "mock_scores" in scores.get("note", "")


def test_scores_are_in_valid_range():
    """Mock scores should be in [0, 1]."""
    evaluator = RAGASEvaluator(groq_api_key="")
    scores = evaluator.evaluate(
        questions=["What is Kafka?"],
        answers=["Kafka is a streaming platform."],
        contexts=[["Kafka is used for event streaming."]],
    )
    for key in ("faithfulness", "answer_relevancy", "context_precision"):
        val = scores[key]
        assert 0.0 <= val <= 1.0, f"{key} = {val} out of range"


def test_mismatched_lengths_raises():
    """Mismatched questions/answers/contexts should raise ValueError."""
    evaluator = RAGASEvaluator(groq_api_key="fake_key_to_bypass_mock")
    with pytest.raises(ValueError, match="same length"):
        evaluator.evaluate(
            questions=["q1", "q2"],
            answers=["a1"],
            contexts=[["c1"], ["c2"]],
        )


def test_evaluate_multiple_questions():
    """Evaluator should handle batches without errors."""
    evaluator = RAGASEvaluator(groq_api_key="")
    scores = evaluator.evaluate(
        questions=["Q1?", "Q2?", "Q3?"],
        answers=["A1", "A2", "A3"],
        contexts=[["C1"], ["C2"], ["C3"]],
    )
    assert isinstance(scores, dict)
    assert len(scores) >= 3
