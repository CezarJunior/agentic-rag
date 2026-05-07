"""Tests for the LangGraph RAG graph routing and execution."""
from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.graph.rag_graph import RAGState, _node_run_calculator, _route_decision
from src.tools.calculator_tool import safe_calculate
from src.tools.sql_tool import SQLTool


# ── Calculator tool tests ─────────────────────────────────────────────────────

def test_safe_calculate_basic():
    assert safe_calculate("2 + 2") == "4"


def test_safe_calculate_expression():
    result = safe_calculate("10 * 5 - 3")
    assert result == "47"


def test_safe_calculate_natural_language():
    result = safe_calculate("what is 100 / 4?")
    assert result == "25"


def test_safe_calculate_division_by_zero():
    result = safe_calculate("1 / 0")
    assert "zero" in result.lower() or "error" in result.lower()


# ── SQL tool tests ────────────────────────────────────────────────────────────

def test_sql_tool_count():
    import pandas as pd

    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    tool = SQLTool({"my_table": df})
    result = tool.run("how many rows in my_table?")
    assert "3" in result


def test_sql_tool_empty_dataframes():
    tool = SQLTool({})
    result = tool.run("count rows")
    assert "no structured data" in result.lower()


def test_sql_tool_blocks_mutations():
    import pandas as pd

    df = pd.DataFrame({"a": [1, 2]})
    tool = SQLTool({"t": df})
    result = tool.run("DROP TABLE t")
    assert "blocked" in result.lower()


# ── Routing tests ─────────────────────────────────────────────────────────────

def test_route_decision_rag():
    state: RAGState = {
        "query": "What is ETL?",
        "route": "rag",
        "context": [],
        "answer": "",
        "sources": [],
        "metadata_filter": {},
    }
    assert _route_decision(state) == "retrieve_context"


def test_route_decision_calculator():
    state: RAGState = {
        "query": "2 + 2",
        "route": "calculator",
        "context": [],
        "answer": "",
        "sources": [],
        "metadata_filter": {},
    }
    assert _route_decision(state) == "run_calculator"


def test_calculator_node():
    state: RAGState = {
        "query": "3 * 7",
        "route": "calculator",
        "context": [],
        "answer": "",
        "sources": [],
        "metadata_filter": {},
    }
    result = _node_run_calculator(state)
    assert "21" in result["answer"]
    assert result["sources"] == ["calculator"]
