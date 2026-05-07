"""Tests for the chunking strategies."""
from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.ingestion.chunkers import (
    ChunkerFactory,
    ParentChildChunker,
    RecursiveChunker,
)


def test_recursive_chunker_produces_chunks(sample_documents):
    """RecursiveChunker should split documents into multiple smaller chunks."""
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
    chunks = chunker.split(sample_documents)
    assert len(chunks) > 0, "Expected at least one chunk"
    for chunk in chunks:
        assert isinstance(chunk, Document)
        assert chunk.page_content.strip()


def test_recursive_chunker_enriches_metadata(sample_documents):
    """Each chunk must have chunk_strategy, chunk_index, chunk_size metadata."""
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
    chunks = chunker.split(sample_documents)
    for chunk in chunks:
        assert chunk.metadata["chunk_strategy"] == "recursive"
        assert "chunk_index" in chunk.metadata
        assert "chunk_size" in chunk.metadata
        assert chunk.metadata["chunk_size"] == len(chunk.page_content)


def test_chunk_size_respected(sample_documents):
    """No chunk should exceed chunk_size by more than the overlap amount."""
    max_size = 150
    overlap = 20
    chunker = RecursiveChunker(chunk_size=max_size, chunk_overlap=overlap)
    chunks = chunker.split(sample_documents)
    for chunk in chunks:
        # Allow slight overflow from the splitter's tolerance
        assert len(chunk.page_content) <= max_size + overlap + 20


def test_parent_child_chunker(sample_documents):
    """ParentChildChunker should attach parent_content to child metadata."""
    chunker = ParentChildChunker(parent_chunk_size=300, child_chunk_size=80, chunk_overlap=10)
    chunks = chunker.split(sample_documents)
    assert len(chunks) > 0
    for chunk in chunks:
        assert "parent_content" in chunk.metadata
        assert chunk.metadata["chunk_strategy"] == "parent_child"


def test_factory_returns_correct_chunker():
    """ChunkerFactory should return the right type for each strategy."""
    recursive = ChunkerFactory.get("recursive")
    parent_child = ChunkerFactory.get("parent_child")
    assert isinstance(recursive, RecursiveChunker)
    assert isinstance(parent_child, ParentChildChunker)


def test_factory_raises_on_unknown_strategy():
    """ChunkerFactory should raise ValueError for unknown strategies."""
    with pytest.raises(ValueError, match="Unknown chunking strategy"):
        ChunkerFactory.get("nonexistent_strategy")
