"""Chunking and retrieval metrics for the dashboard tab.

Provides comparison DataFrames for:
  - chunking strategies (num_chunks, avg_size, min/max, overlap_ratio)
  - retrieval hit rate across sample queries
"""
from __future__ import annotations

from typing import Optional


def compute_chunking_metrics(
    docs: list,
    chunks_dict: dict[str, list],
) -> "pd.DataFrame":
    """Compare chunking strategies across key metrics.

    Parameters
    ----------
    docs:
        Original (pre-chunked) documents.
    chunks_dict:
        Dict mapping strategy name → list of chunk Documents.
        Example: ``{"recursive": [...], "semantic": [...], "parent_child": [...]}``.

    Returns
    -------
    pd.DataFrame
        Columns: strategy, num_chunks, avg_chunk_size, min_size, max_size,
        overlap_ratio, total_chars, docs_processed.
    """
    import pandas as pd

    total_doc_chars = sum(len(d.page_content) for d in docs)
    rows = []

    for strategy, chunks in chunks_dict.items():
        if not chunks:
            continue
        sizes = [len(c.page_content) for c in chunks]
        total_chunk_chars = sum(sizes)
        overlap_ratio = (
            round((total_chunk_chars - total_doc_chars) / max(total_doc_chars, 1), 4)
            if total_doc_chars > 0
            else 0.0
        )
        rows.append(
            {
                "strategy": strategy,
                "num_chunks": len(chunks),
                "avg_chunk_size": round(sum(sizes) / len(sizes), 1),
                "min_size": min(sizes),
                "max_size": max(sizes),
                "overlap_ratio": overlap_ratio,
                "total_chars": total_chunk_chars,
                "docs_processed": len(docs),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "strategy",
                "num_chunks",
                "avg_chunk_size",
                "min_size",
                "max_size",
                "overlap_ratio",
                "total_chars",
                "docs_processed",
            ]
        )

    return pd.DataFrame(rows).sort_values("strategy").reset_index(drop=True)


def compute_retrieval_metrics(
    queries: list[str],
    searcher,
    k: int = 5,
) -> dict:
    """Estimate retrieval quality metrics over a set of sample queries.

    Parameters
    ----------
    queries:
        List of test query strings.
    searcher:
        :class:`HybridSearcher` instance.
    k:
        Number of results to retrieve per query.

    Returns
    -------
    dict
        Keys: num_queries, avg_results, queries_with_results, hit_rate.
    """
    if not queries or not searcher.is_ready:
        return {
            "num_queries": len(queries),
            "avg_results": 0.0,
            "queries_with_results": 0,
            "hit_rate": 0.0,
        }

    result_counts = []
    for q in queries:
        try:
            results = searcher.search(q, k=k)
            result_counts.append(len(results))
        except Exception:  # noqa: BLE001
            result_counts.append(0)

    queries_with_results = sum(1 for c in result_counts if c > 0)
    return {
        "num_queries": len(queries),
        "avg_results": round(sum(result_counts) / max(len(result_counts), 1), 2),
        "queries_with_results": queries_with_results,
        "hit_rate": round(queries_with_results / max(len(queries), 1), 4),
    }


def build_bar_chart_data(metrics_df: "pd.DataFrame") -> tuple:
    """Convert metrics DataFrame to lists suitable for Gradio bar charts.

    Parameters
    ----------
    metrics_df:
        DataFrame from :func:`compute_chunking_metrics`.

    Returns
    -------
    tuple[list, list, list]
        (strategy_labels, num_chunks_values, avg_size_values)
    """
    if metrics_df.empty:
        return [], [], []

    labels = metrics_df["strategy"].tolist()
    num_chunks = metrics_df["num_chunks"].tolist()
    avg_sizes = metrics_df["avg_chunk_size"].tolist()
    return labels, num_chunks, avg_sizes
