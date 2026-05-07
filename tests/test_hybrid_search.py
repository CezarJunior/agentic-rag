"""Tests for hybrid search (FAISS + BM25 + RRF)."""
from __future__ import annotations

import pytest

from src.retrieval.bm25_store import BM25Store
from src.retrieval.hybrid_search import HybridSearcher


class _MockFAISSStore:
    """Minimal FAISS stand-in using simple string matching."""

    def __init__(self, docs):
        self._docs = docs

    @property
    def is_ready(self):
        return True

    def search(self, query, k=5):
        query_lower = query.lower()
        scored = sorted(
            self._docs,
            key=lambda d: sum(1 for w in query_lower.split() if w in d.page_content.lower()),
            reverse=True,
        )
        return scored[:k]


def test_bm25_search_returns_results(sample_chunks):
    """BM25Store should return documents ranked by relevance."""
    store = BM25Store()
    store.build(sample_chunks)
    results = store.search("Kafka streaming", k=3)
    assert len(results) > 0
    assert len(results) <= 3
    doc, score = results[0]
    assert hasattr(doc, "page_content")
    assert score >= 0.0


def test_bm25_empty_query(sample_chunks):
    """BM25 should handle empty queries gracefully (all scores zero)."""
    store = BM25Store()
    store.build(sample_chunks)
    results = store.search("", k=3)
    assert isinstance(results, list)


def test_hybrid_search_deduplicates(sample_chunks):
    """HybridSearcher must not return duplicate documents."""
    from src.retrieval.hybrid_search import HybridSearcher

    bm25 = BM25Store()
    bm25.build(sample_chunks)
    faiss = _MockFAISSStore(sample_chunks)
    searcher = HybridSearcher(faiss, bm25)

    results = searcher.search("Kafka event streaming", k=5)
    contents = [d.page_content for d in results]
    # Deduplicated: no duplicates
    assert len(contents) == len(set(contents))


def test_rrf_scores_attached(sample_chunks):
    """Each result from HybridSearcher should have an rrf_score in metadata."""
    bm25 = BM25Store()
    bm25.build(sample_chunks)
    faiss = _MockFAISSStore(sample_chunks)
    searcher = HybridSearcher(faiss, bm25)

    results = searcher.search("data pipeline ETL", k=3)
    for doc in results:
        assert "rrf_score" in doc.metadata
        assert doc.metadata["rrf_score"] > 0.0


def test_metadata_filter(sample_chunks):
    """HybridSearcher should respect metadata_filter constraints."""
    bm25 = BM25Store()
    bm25.build(sample_chunks)
    faiss = _MockFAISSStore(sample_chunks)
    searcher = HybridSearcher(faiss, bm25)

    # Filter for a source that doesn't exist
    results = searcher.search(
        "Kafka",
        k=5,
        metadata_filter={"source": "nonexistent_file_xyz.txt"},
    )
    assert results == []
