"""Hybrid search combining FAISS (dense) and BM25 (sparse) via RRF fusion.

Reciprocal Rank Fusion (RRF) formula:
    score(d) = Σ_r  weight_r / (rank(d, r) + k)

where k=60 (the standard smoothing constant from the original RRF paper).
"""
from __future__ import annotations

import hashlib
from typing import Optional


class HybridSearcher:
    """Fuses FAISS and BM25 rankings using Reciprocal Rank Fusion.

    Parameters
    ----------
    faiss_store:
        A built :class:`FAISSStore` instance.
    bm25_store:
        A built :class:`BM25Store` instance.
    rrf_k:
        RRF smoothing constant (default 60, from the original paper).
    """

    def __init__(
        self,
        faiss_store,
        bm25_store,
        rrf_k: int = 60,
    ) -> None:
        self.faiss_store = faiss_store
        self.bm25_store = bm25_store
        self.rrf_k = rrf_k

    # ── helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _content_hash(text: str) -> str:
        """MD5 hash of document content for deduplication."""
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    # ── public API ────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        k: int = 5,
        faiss_weight: float = 0.6,
        bm25_weight: float = 0.4,
        metadata_filter: Optional[dict] = None,
    ) -> list:
        """Run hybrid search and return top-*k* fused Documents.

        Parameters
        ----------
        query:
            The user query string.
        k:
            Number of final results to return.
        faiss_weight:
            Weight applied to FAISS ranks in RRF (0-1).
        bm25_weight:
            Weight applied to BM25 ranks in RRF (0-1).
        metadata_filter:
            Optional dict of metadata key→value pairs. Documents not matching
            ALL filters are excluded from results.

        Returns
        -------
        list[Document]
            Deduplicated, RRF-fused results sorted by descending score.
        """
        candidate_k = max(k * 3, 20)  # fetch more candidates before fusion

        # ── dense retrieval ───────────────────────────────────────────────
        faiss_docs: list = []
        if self.faiss_store.is_ready:
            try:
                faiss_docs = self.faiss_store.search(query, k=candidate_k)
            except Exception:  # noqa: BLE001
                faiss_docs = []

        # ── sparse retrieval ──────────────────────────────────────────────
        bm25_results: list[tuple] = []
        if self.bm25_store.is_ready:
            try:
                bm25_results = self.bm25_store.search(query, k=candidate_k)
            except Exception:  # noqa: BLE001
                bm25_results = []

        bm25_docs = [doc for doc, _ in bm25_results]

        # ── metadata filtering ────────────────────────────────────────────
        if metadata_filter:
            faiss_docs = [
                d for d in faiss_docs if self._matches_filter(d, metadata_filter)
            ]
            bm25_docs = [
                d for d in bm25_docs if self._matches_filter(d, metadata_filter)
            ]

        # ── RRF fusion ────────────────────────────────────────────────────
        rrf_scores: dict[str, float] = {}
        hash_to_doc: dict[str, object] = {}

        for rank, doc in enumerate(faiss_docs):
            h = self._content_hash(doc.page_content)
            hash_to_doc[h] = doc
            rrf_scores[h] = rrf_scores.get(h, 0.0) + faiss_weight / (
                rank + self.rrf_k
            )

        for rank, doc in enumerate(bm25_docs):
            h = self._content_hash(doc.page_content)
            hash_to_doc[h] = doc
            rrf_scores[h] = rrf_scores.get(h, 0.0) + bm25_weight / (
                rank + self.rrf_k
            )

        # ── sort & return top-k ───────────────────────────────────────────
        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for h, score in ranked[:k]:
            doc = hash_to_doc[h]
            doc.metadata["rrf_score"] = round(score, 6)
            results.append(doc)

        return results

    @staticmethod
    def _matches_filter(doc, metadata_filter: dict) -> bool:
        """Return True if document metadata satisfies all filter conditions."""
        for key, value in metadata_filter.items():
            doc_val = doc.metadata.get(key, "")
            if isinstance(doc_val, str) and isinstance(value, str):
                if value.lower() not in doc_val.lower():
                    return False
            elif doc_val != value:
                return False
        return True

    @property
    def is_ready(self) -> bool:
        """True if at least one underlying store is ready."""
        return self.faiss_store.is_ready or self.bm25_store.is_ready
