"""CrossEncoder reranker using sentence-transformers.

Takes a list of candidate Documents retrieved by the hybrid searcher and
re-scores them against the query using a cross-encoder model, which achieves
higher precision than bi-encoder similarity at the cost of speed.
"""
from __future__ import annotations

from typing import Optional


class CrossEncoderReranker:
    """Reranks documents using a CrossEncoder model.

    Parameters
    ----------
    model_name:
        HuggingFace model id. Defaults to ``cross-encoder/ms-marco-MiniLM-L-6-v2``.
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        from src.config import RERANKER_MODEL

        self.model_name: str = model_name or RERANKER_MODEL
        self._model = None

    # ── lazy load ─────────────────────────────────────────────────────────

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
            except ImportError:
                raise ImportError(
                    "sentence-transformers is required for reranking: "
                    "pip install sentence-transformers"
                )
        return self._model

    # ── public API ────────────────────────────────────────────────────────

    def rerank(self, query: str, docs: list, top_k: int = 3) -> list:
        """Rerank *docs* against *query* and return the top-*top_k* results.

        Parameters
        ----------
        query:
            The user query.
        docs:
            Candidate Documents to rerank.
        top_k:
            How many top results to return.

        Returns
        -------
        list[Document]
            Top documents sorted by descending cross-encoder score.
        """
        if not docs:
            return []

        top_k = min(top_k, len(docs))
        model = self._get_model()

        pairs = [(query, doc.page_content) for doc in docs]
        scores = model.predict(pairs)

        scored = sorted(
            zip(docs, scores), key=lambda x: float(x[1]), reverse=True
        )

        results = []
        for doc, score in scored[:top_k]:
            doc.metadata["rerank_score"] = round(float(score), 6)
            results.append(doc)

        return results
