"""Chunking strategies for document splitting.

Provides three strategies:
  - recursive  : RecursiveCharacterTextSplitter (fast, general purpose)
  - semantic   : SemanticChunker (embedding-aware, from langchain_experimental)
  - parent_child: Two-level split — large parent chunks + small child chunks
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence


class BaseChunker(ABC):
    """Abstract base class for all chunkers."""

    @abstractmethod
    def split(self, docs: list) -> list:
        """Split documents into chunks.

        Parameters
        ----------
        docs:
            List of LangChain Documents to split.

        Returns
        -------
        list[Document]
            Flat list of chunk Documents with enriched metadata.
        """
        ...

    # ── helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _enrich(chunks: list, strategy: str) -> list:
        """Add chunk_strategy, chunk_index, chunk_size to each chunk."""
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_strategy"] = strategy
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_size"] = len(chunk.page_content)
        return chunks


class RecursiveChunker(BaseChunker):
    """Splits text recursively on paragraph / sentence / word boundaries."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, docs: list) -> list:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            add_start_index=True,
        )
        chunks = splitter.split_documents(docs)
        return self._enrich(chunks, "recursive")


class SemanticChunker(BaseChunker):
    """Semantic-aware chunker using sentence embeddings.

    Falls back to RecursiveCharacterTextSplitter with a smaller window
    if langchain_experimental is not installed or the embedding model
    fails to load (no API key required — local HuggingFace model).
    """

    def __init__(
        self,
        embed_model: str | None = None,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
    ) -> None:
        from src.config import EMBED_MODEL

        self.embed_model = embed_model or EMBED_MODEL
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, docs: list) -> list:
        try:
            from langchain_experimental.text_splitter import (
                SemanticChunker as _SC,
            )
            from langchain_huggingface import HuggingFaceEmbeddings

            embeddings = HuggingFaceEmbeddings(
                model_name=self.embed_model,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            splitter = _SC(embeddings, breakpoint_threshold_type="percentile")
            chunks = splitter.split_documents(docs)
        except Exception:  # noqa: BLE001
            # Graceful fallback
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size // 2,
                chunk_overlap=self.chunk_overlap,
            )
            chunks = splitter.split_documents(docs)

        return self._enrich(chunks, "semantic")


class ParentChildChunker(BaseChunker):
    """Two-level chunking: large parent contexts + small child chunks.

    Stores parent chunks in metadata so the retriever can expand context
    at query time. The returned list contains only *child* chunks, but
    each carries a ``parent_content`` key in its metadata.
    """

    def __init__(
        self,
        parent_chunk_size: int = 1024,
        child_chunk_size: int = 256,
        chunk_overlap: int = 20,
    ) -> None:
        self.parent_chunk_size = parent_chunk_size
        self.child_chunk_size = child_chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, docs: list) -> list:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.parent_chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.child_chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        all_children: list = []
        parent_chunks = parent_splitter.split_documents(docs)
        for p_idx, parent in enumerate(parent_chunks):
            children = child_splitter.split_documents([parent])
            for child in children:
                child.metadata["parent_content"] = parent.page_content[
                    :200
                ]  # truncated for storage
                child.metadata["parent_index"] = p_idx
            all_children.extend(children)

        return self._enrich(all_children, "parent_child")


class ChunkerFactory:
    """Factory that returns the correct chunker for a given strategy name."""

    _registry: dict[str, type[BaseChunker]] = {
        "recursive": RecursiveChunker,
        "semantic": SemanticChunker,
        "parent_child": ParentChildChunker,
    }

    @staticmethod
    def get(
        strategy: str,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
    ) -> BaseChunker:
        """Return an instantiated chunker for *strategy*.

        Parameters
        ----------
        strategy:
            One of ``"recursive"``, ``"semantic"``, ``"parent_child"``.
        chunk_size:
            Target chunk size in characters.
        chunk_overlap:
            Overlap between consecutive chunks.

        Raises
        ------
        ValueError
            If *strategy* is not registered.
        """
        strategy = strategy.lower().strip()
        klass = ChunkerFactory._registry.get(strategy)
        if klass is None:
            raise ValueError(
                f"Unknown chunking strategy '{strategy}'. "
                f"Choose from: {sorted(ChunkerFactory._registry)}"
            )
        if strategy == "parent_child":
            return klass(
                parent_chunk_size=chunk_size * 2,
                child_chunk_size=chunk_size // 2,
                chunk_overlap=chunk_overlap,
            )
        return klass(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    @staticmethod
    def list_strategies() -> list[str]:
        """Return all registered strategy names."""
        return sorted(ChunkerFactory._registry.keys())
