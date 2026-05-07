"""BM25 sparse retriever using rank-bm25.

Provides keyword-based retrieval that complements dense FAISS search in the
hybrid pipeline.
"""
from __future__ import annotations

import re
from typing import Optional


class BM25Store:
    """BM25Okapi index over a collection of Documents.

    Attributes
    ----------
    bm25:
        The underlying BM25Okapi object (set after build).
    corpus:
        Tokenised document list (parallel to ``_docs``).
    """

    def __init__(self) -> None:
        self.bm25 = None
        self._docs: list = []
        self._tokenised_corpus: list[list[str]] = []

    # ── tokenisation ─────────────────────────────────────────────────────

    @staticmethod
    def _tokenise(text: str) -> list[str]:
        """Lowercase whitespace tokeniser with punctuation stripping."""
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        return [tok for tok in text.split() if tok]

    # ── public API ────────────────────────────────────────────────────────

    def build(self, chunks: list) -> None:
        """Build the BM25 index from a list of Documents.

        Parameters
        ----------
        chunks:
            List of LangChain Documents to index.
        """
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError(
                "rank-bm25 is required: pip install rank-bm25"
            )

        if not chunks:
            raise ValueError("Cannot build BM25 index from empty chunk list.")

        self._docs = list(chunks)
        self._tokenised_corpus = [
            self._tokenise(doc.page_content) for doc in self._docs
        ]
        self.bm25 = BM25Okapi(self._tokenised_corpus)

    def search(self, query: str, k: int = 5) -> list[tuple]:
        """Return the top-*k* Documents with BM25 scores.

        Parameters
        ----------
        query:
            Search query string.
        k:
            Number of results to return.

        Returns
        -------
        list[tuple[Document, float]]
            Sorted descending by BM25 score.
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built. Call build() first.")

        tokenised_query = self._tokenise(query)
        scores = self.bm25.get_scores(tokenised_query)

        # pair (doc, score) and sort
        scored = sorted(
            zip(self._docs, scores), key=lambda x: x[1], reverse=True
        )
        return [(doc, float(score)) for doc, score in scored[:k]]

    def get_all_docs(self) -> list:
        """Return all indexed Documents."""
        return list(self._docs)

    @property
    def is_ready(self) -> bool:
        """True if the index has been built."""
        return self.bm25 is not None

    @property
    def num_docs(self) -> int:
        """Number of indexed documents."""
        return len(self._docs)
