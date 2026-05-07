"""Central configuration for the agentic-rag project."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
INDEXES_DIR: Path = PROJECT_ROOT / "indexes"
SAMPLES_DIR: Path = DATA_DIR / "samples"

# Create dirs on import so the rest of the code never has to
for _dir in (DATA_DIR, INDEXES_DIR, SAMPLES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ── LLM ───────────────────────────────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ── Embeddings & Reranker ─────────────────────────────────────────────────
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL: str = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# ── Chunking defaults ─────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

# ── Retrieval defaults ────────────────────────────────────────────────────
TOP_K: int = int(os.getenv("TOP_K", "5"))
RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "3"))
FAISS_WEIGHT: float = float(os.getenv("FAISS_WEIGHT", "0.6"))
BM25_WEIGHT: float = float(os.getenv("BM25_WEIGHT", "0.4"))
RRF_K: int = int(os.getenv("RRF_K", "60"))
