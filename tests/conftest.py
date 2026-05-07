"""Shared pytest fixtures for the agentic-rag test suite."""
from __future__ import annotations

import pytest
from langchain_core.documents import Document


# ── Document fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def sample_documents() -> list[Document]:
    """A small list of LangChain Documents for testing ingestion."""
    return [
        Document(
            page_content=(
                "Apache Kafka is a distributed event streaming platform. "
                "It is used to build real-time data pipelines and streaming applications."
            ),
            metadata={"source": "test_doc_1.txt", "file_type": "txt"},
        ),
        Document(
            page_content=(
                "ETL stands for Extract, Transform, Load. "
                "It is a classic data integration pattern used in data warehousing."
            ),
            metadata={"source": "test_doc_2.txt", "file_type": "txt"},
        ),
        Document(
            page_content=(
                "Microservices architecture decomposes monolithic applications "
                "into small, independently deployable services. Each service owns "
                "its own database and communicates via APIs."
            ),
            metadata={"source": "test_doc_3.txt", "file_type": "txt"},
        ),
        Document(
            page_content=(
                "FAISS is Facebook AI Similarity Search. It provides efficient "
                "nearest-neighbor search over dense vector embeddings."
            ),
            metadata={"source": "test_doc_4.txt", "file_type": "txt"},
        ),
        Document(
            page_content=(
                "BM25 is a probabilistic retrieval function used in information "
                "retrieval. It ranks documents by term frequency and inverse document frequency."
            ),
            metadata={"source": "test_doc_5.txt", "file_type": "txt"},
        ),
    ]


@pytest.fixture
def sample_chunks(sample_documents) -> list[Document]:
    """Pre-chunked documents using the recursive strategy."""
    from src.ingestion.chunkers import ChunkerFactory

    chunker = ChunkerFactory.get("recursive", chunk_size=128, chunk_overlap=20)
    return chunker.split(sample_documents)


# ── Mock LLM fixture ──────────────────────────────────────────────────────────

class _MockLLM:
    """Minimal ChatModel stub for testing the graph without a real LLM."""

    def invoke(self, messages):
        # Return a simple mock response
        class _Resp:
            content = "rag"  # default route — also used for answer generation

        return _Resp()


@pytest.fixture
def mock_groq_llm() -> _MockLLM:
    """A mock ChatGroq that returns deterministic responses."""
    return _MockLLM()
