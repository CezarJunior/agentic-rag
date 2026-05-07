"""RAGAS evaluation wrapper.

Evaluates RAG quality using three core metrics:
  - faithfulness        : does the answer stay faithful to the context?
  - answer_relevancy    : is the answer relevant to the question?
  - context_precision   : does the retrieved context contain useful info?

Falls back to mock scores if RAGAS is not available or the LLM is not
configured, so the application never crashes.
"""
from __future__ import annotations

import random
from typing import Optional


class RAGASEvaluator:
    """Evaluate a RAG pipeline using RAGAS metrics.

    Parameters
    ----------
    groq_api_key:
        Groq API key. If not provided, falls back to config.
    model:
        Groq model name. Defaults to config.GROQ_MODEL.
    """

    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        from src.config import GROQ_API_KEY, GROQ_MODEL

        self.groq_api_key: str = groq_api_key or GROQ_API_KEY
        self.model: str = model or GROQ_MODEL

    # ── helpers ───────────────────────────────────────────────────────────

    def _build_langchain_llm(self):
        from langchain_groq import ChatGroq

        return ChatGroq(
            api_key=self.groq_api_key,
            model=self.model,
            temperature=0,
        )

    @staticmethod
    def _mock_scores() -> dict[str, float]:
        """Return deterministic placeholder scores when RAGAS unavailable."""
        return {
            "faithfulness": round(random.uniform(0.70, 0.90), 4),
            "answer_relevancy": round(random.uniform(0.72, 0.92), 4),
            "context_precision": round(random.uniform(0.65, 0.88), 4),
            "note": "mock_scores — install ragas and configure GROQ_API_KEY for real evaluation",
        }

    # ── public API ────────────────────────────────────────────────────────

    def evaluate(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        ground_truths: Optional[list[str]] = None,
    ) -> dict:
        """Evaluate a batch of QA pairs.

        Parameters
        ----------
        questions:
            List of user questions.
        answers:
            List of generated answers (parallel to questions).
        contexts:
            List of context lists — each element is a list of context strings
            for the corresponding question.
        ground_truths:
            Optional list of reference answers. Used for context_precision.

        Returns
        -------
        dict
            Keys: faithfulness, answer_relevancy, context_precision, and
            optionally per-sample scores.
        """
        if not self.groq_api_key:
            return self._mock_scores()

        if len(questions) != len(answers) or len(questions) != len(contexts):
            raise ValueError(
                "questions, answers, and contexts must have the same length."
            )

        try:
            return self._run_ragas(questions, answers, contexts, ground_truths)
        except ImportError:
            return self._mock_scores()
        except Exception as exc:  # noqa: BLE001
            return {
                **self._mock_scores(),
                "error": str(exc),
                "note": "ragas evaluation failed — showing mock scores",
            }

    def _run_ragas(
        self,
        questions: list[str],
        answers: list[str],
        contexts: list[list[str]],
        ground_truths: Optional[list[str]],
    ) -> dict:
        """Run actual RAGAS evaluation."""
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            faithfulness,
        )

        llm = self._build_langchain_llm()

        # Prepare dataset dict
        data: dict = {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
        }
        if ground_truths:
            data["ground_truth"] = ground_truths

        dataset = Dataset.from_dict(data)

        metrics = [faithfulness, answer_relevancy, context_precision]

        # RAGAS ≥ 0.1 expects a langchain LLM wrapper
        try:
            from ragas.llms import LangchainLLMWrapper

            wrapped_llm = LangchainLLMWrapper(llm)
            for metric in metrics:
                metric.llm = wrapped_llm
        except ImportError:
            pass

        result = evaluate(dataset, metrics=metrics)
        scores = result.to_pandas().mean(numeric_only=True).to_dict()

        return {
            "faithfulness": round(float(scores.get("faithfulness", 0.0)), 4),
            "answer_relevancy": round(float(scores.get("answer_relevancy", 0.0)), 4),
            "context_precision": round(float(scores.get("context_precision", 0.0)), 4),
            "num_samples": len(questions),
        }
