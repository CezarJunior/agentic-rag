"""Pandas-based structured query tool.

Executes natural language or DataFrame query() expressions safely.
Only supports read-only operations (no mutations).
"""
from __future__ import annotations

import re
from typing import Optional


class SQLTool:
    """Run structured queries against in-memory Pandas DataFrames.

    Parameters
    ----------
    dataframes:
        Dict mapping table names to pandas DataFrames, e.g.
        ``{"pipeline_metrics": df}``.
    """

    def __init__(self, dataframes: dict) -> None:
        self.dataframes: dict = dataframes

    # ── helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _is_safe(query: str) -> bool:
        """Block obviously mutating operations."""
        unsafe = re.compile(
            r"\b(drop|delete|truncate|insert|update|alter|create|exec|execute)\b",
            re.IGNORECASE,
        )
        return not bool(unsafe.search(query))

    def _describe_schema(self) -> str:
        if not self.dataframes:
            return "No structured data loaded."
        lines = []
        for name, df in self.dataframes.items():
            lines.append(f"Table '{name}': columns = {list(df.columns)}, rows = {len(df)}")
        return "\n".join(lines)

    # ── public API ────────────────────────────────────────────────────────

    def run(self, query: str) -> str:
        """Execute *query* against the loaded DataFrames.

        Supports two modes:
        1. Natural keyword query — detects table name and filters columns.
        2. DataFrame .query() expression — passed directly to ``df.query()``.

        Parameters
        ----------
        query:
            Natural language question or pandas query expression.

        Returns
        -------
        str
            Human-readable result or error message.
        """
        import pandas as pd

        if not self.dataframes:
            return "No structured data is loaded. Upload a CSV or Excel file first."

        if not self._is_safe(query):
            return "Blocked: only read operations are allowed."

        # ── try to identify which table the query refers to ───────────────
        target_df: Optional[object] = None
        target_name: str = ""
        for name, df in self.dataframes.items():
            if name.lower() in query.lower():
                target_df = df
                target_name = name
                break
        if target_df is None:
            # Default to first table
            target_name, target_df = next(iter(self.dataframes.items()))

        # ── try pandas .query() expression first ─────────────────────────
        # Extract expression between quotes or after SELECT/WHERE keywords
        expr_match = re.search(r"where\s+(.+?)(?:\s+limit|\s*$)", query, re.IGNORECASE)
        if expr_match:
            expr = expr_match.group(1).strip()
            try:
                result_df = target_df.query(expr)
                if result_df.empty:
                    return f"No rows matched the filter: {expr}"
                return result_df.to_string(index=False)
            except Exception:  # noqa: BLE001
                pass

        # ── keyword-based aggregation ─────────────────────────────────────
        query_lower = query.lower()
        try:
            if any(w in query_lower for w in ["count", "how many"]):
                return f"Row count for '{target_name}': {len(target_df)}"

            if "average" in query_lower or "mean" in query_lower or "avg" in query_lower:
                num_cols = target_df.select_dtypes(include="number").columns
                if len(num_cols):
                    means = target_df[num_cols].mean().round(2).to_dict()
                    return f"Averages in '{target_name}': {means}"

            if "max" in query_lower or "maximum" in query_lower:
                num_cols = target_df.select_dtypes(include="number").columns
                if len(num_cols):
                    maxes = target_df[num_cols].max().to_dict()
                    return f"Maximums in '{target_name}': {maxes}"

            if "min" in query_lower or "minimum" in query_lower:
                num_cols = target_df.select_dtypes(include="number").columns
                if len(num_cols):
                    mins = target_df[num_cols].min().to_dict()
                    return f"Minimums in '{target_name}': {mins}"

            if "sum" in query_lower or "total" in query_lower:
                num_cols = target_df.select_dtypes(include="number").columns
                if len(num_cols):
                    sums = target_df[num_cols].sum().to_dict()
                    return f"Sums in '{target_name}': {sums}"

            # Fallback — show first 5 rows
            return (
                f"Schema: {self._describe_schema()}\n\n"
                f"Sample rows from '{target_name}':\n"
                + target_df.head(5).to_string(index=False)
            )
        except Exception as exc:  # noqa: BLE001
            return f"Query error: {exc}"

    def add_dataframe(self, name: str, df) -> None:
        """Register a new DataFrame under *name*."""
        self.dataframes[name] = df

    def list_tables(self) -> list[str]:
        """Return names of all registered tables."""
        return list(self.dataframes.keys())
