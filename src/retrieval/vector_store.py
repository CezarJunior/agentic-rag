"""FAISS vector store wrapper.

Wraps LangChain's FAISS integration with a clean build/save/load/search API
using local HuggingFace embeddings (no API key required).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional


class FAISSStore:
    """FAISS-backed dense retriever using local sentence-transformer embeddings.

    Attributes
    ----------
    index:
        The underlying LangChain FAISS object (set after build or load).
    embed_model:
        Name of the HuggingFace embedding model to use.
    """

    def __init__(self, embed_model: Optional[str] = None) -> None:
        from src.config import EMBED_MODEL

        self.embed_model: str = embed_model or EMBED_MODEL
        self.index = None
        self._embeddings = None

    # ── private ──────────────────────────────────────────────────────────

    def _get_embeddings(self):
        if self._embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings

            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.embed_model,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    # ── public API ────────────────────────────────────────────────────────

    def build(self, chunks: list) -> None:
        """Build the FAISS index from a list of Documents.

        Parameters
        ----------
        chunks:
            List of LangChain Documents to index.
        """
        from langchain_community.vectorstores import FAISS

        if not chunks:
            raise ValueError("Cannot build FAISS index from empty chunk list.")
        self.index = FAISS.from_documents(chunks, self._get_embeddings())

    def save(self, path: str | Path) -> None:
        """Persist the index to *path* (directory).

        Parameters
        ----------
        path:
            Directory to save the FAISS index files.
        """
        if self.index is None:
            raise RuntimeError("Index has not been built. Call build() first.")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.index.save_local(str(path))

    def load(self, path: str | Path) -> None:
        """Load a previously saved index from *path*.

        Parameters
        ----------
        path:
            Directory containing the FAISS index files.
        """
        from langchain_community.vectorstores import FAISS

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"FAISS index directory not found: {path}")
        self.index = FAISS.load_local(
            str(path),
            self._get_embeddings(),
            allow_dangerous_deserialization=True,
        )

    def search(self, query: str, k: int = 5) -> list:
        """Return the top-*k* most similar Documents for *query*.

        Parameters
        ----------
        query:
            Search query string.
        k:
            Number of results to return.

        Returns
        -------
        list[Document]
        """
        if self.index is None:
            raise RuntimeError("Index is empty. Call build() or load() first.")
        return self.index.similarity_search(query, k=k)

    def search_with_scores(self, query: str, k: int = 5) -> list[tuple]:
        """Return top-*k* Documents with their similarity scores.

        Returns
        -------
        list[tuple[Document, float]]
        """
        if self.index is None:
            raise RuntimeError("Index is empty. Call build() or load() first.")
        return self.index.similarity_search_with_score(query, k=k)

    @property
    def is_ready(self) -> bool:
        """True if the index has been built or loaded."""
        return self.index is not None
