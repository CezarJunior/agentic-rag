"""LangGraph StateGraph for agentic query routing and answer generation.

Graph topology
--------------

    ┌─────────────┐
    │ route_query │  (classifies query → rag / sql / calculator)
    └──────┬──────┘
           │
    ┌──────▼──────────────────────────────────┐
    │  conditional edge: _route_decision       │
    └──────┬──────────┬────────────────────────┘
           │          │                        │
    ┌──────▼──┐  ┌────▼─────┐  ┌──────────────▼────┐
    │ retrieve│  │ run_sql  │  │ run_calculator     │
    │ context │  │          │  │                    │
    └──────┬──┘  └────┬─────┘  └──────────────┬────┘
           │          │                        │
    ┌──────▼──┐        │                        │
    │ generate│        │                        │
    │ answer  │        │                        │
    └──────┬──┘        │                        │
           └─────────→ END ←────────────────────┘
"""
from __future__ import annotations

from typing import Any, Optional

from typing_extensions import TypedDict


# ── State schema ──────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    """Typed state that flows through the LangGraph nodes."""

    query: str
    route: str                  # "rag" | "sql" | "calculator"
    context: list[str]
    answer: str
    sources: list[str]
    metadata_filter: dict


# ── Routing logic ─────────────────────────────────────────────────────────────

_ROUTE_PROMPT = """\
You are a query router. Classify the user query into exactly one of these categories:
- "rag"        : factual / knowledge questions that require document retrieval
- "sql"        : structured data questions about tables, rows, metrics, counts
- "calculator" : arithmetic, math expressions, numeric calculations

Respond with ONLY the category label, nothing else.

Query: {query}
Category:"""


def _build_llm(groq_api_key: str, model: str):
    """Initialise a ChatGroq instance."""
    from langchain_groq import ChatGroq

    return ChatGroq(api_key=groq_api_key, model=model, temperature=0)


# ── Node functions ────────────────────────────────────────────────────────────

def _node_route_query(state: RAGState, llm) -> dict:
    """Use the LLM to classify the query into a routing category."""
    from langchain_core.messages import HumanMessage

    prompt = _ROUTE_PROMPT.format(query=state["query"])
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        raw = response.content.strip().lower()
        # Normalise
        if "sql" in raw:
            route = "sql"
        elif "calc" in raw:
            route = "calculator"
        else:
            route = "rag"
    except Exception:  # noqa: BLE001
        route = "rag"

    return {"route": route}


def _node_retrieve_context(state: RAGState, searcher, reranker) -> dict:
    """Hybrid search + CrossEncoder reranking."""
    query = state["query"]
    metadata_filter = state.get("metadata_filter") or {}

    try:
        from src.config import RERANK_TOP_K, TOP_K

        candidates = searcher.search(
            query,
            k=TOP_K,
            metadata_filter=metadata_filter or None,
        )
        if reranker is not None and candidates:
            ranked = reranker.rerank(query, candidates, top_k=RERANK_TOP_K)
        else:
            ranked = candidates[:RERANK_TOP_K]

        context = [doc.page_content for doc in ranked]
        sources = [
            doc.metadata.get("source", doc.metadata.get("file_name", "unknown"))
            for doc in ranked
        ]
    except Exception as exc:  # noqa: BLE001
        context = []
        sources = []

    return {"context": context, "sources": sources}


def _node_generate_answer(state: RAGState, llm) -> dict:
    """Generate an answer using the retrieved context."""
    from langchain_core.messages import HumanMessage

    context_text = "\n\n".join(state.get("context", []))
    if not context_text.strip():
        context_text = "No relevant context found."

    prompt = (
        "You are a helpful AI assistant. Answer the question using ONLY the provided context.\n"
        "If the context does not contain enough information, say so honestly.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {state['query']}\n\n"
        "Answer:"
    )
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        answer = response.content.strip()
    except Exception as exc:  # noqa: BLE001
        answer = f"Error generating answer: {exc}"

    return {"answer": answer}


def _node_run_sql(state: RAGState, sql_tool) -> dict:
    """Execute a structured query via the SQL tool."""
    try:
        result = sql_tool.run(state["query"])
    except Exception as exc:  # noqa: BLE001
        result = f"SQL tool error: {exc}"

    return {"answer": result, "context": [], "sources": ["sql_tool"]}


def _node_run_calculator(state: RAGState) -> dict:
    """Evaluate a math expression safely."""
    from src.tools.calculator_tool import safe_calculate

    result = safe_calculate(state["query"])
    return {"answer": result, "context": [], "sources": ["calculator"]}


# ── Conditional edge ──────────────────────────────────────────────────────────

def _route_decision(state: RAGState) -> str:
    """Return the next node name based on state['route']."""
    route = state.get("route", "rag")
    if route == "sql":
        return "run_sql"
    if route == "calculator":
        return "run_calculator"
    return "retrieve_context"


# ── Graph builder ─────────────────────────────────────────────────────────────

def build_graph(llm, searcher, reranker, sql_tool=None):
    """Compile and return the LangGraph StateGraph.

    Parameters
    ----------
    llm:
        ChatGroq (or any ChatModel) instance.
    searcher:
        :class:`HybridSearcher` instance.
    reranker:
        :class:`CrossEncoderReranker` instance (or None to skip reranking).
    sql_tool:
        :class:`SQLTool` instance (or None to fall back to a stub).

    Returns
    -------
    CompiledGraph
    """
    from functools import partial

    from langgraph.graph import END, StateGraph

    from src.tools.sql_tool import SQLTool

    if sql_tool is None:
        sql_tool = SQLTool({})  # empty — will return "No structured data loaded"

    graph = StateGraph(RAGState)

    # ── nodes ──────────────────────────────────────────────────────────────
    graph.add_node(
        "route_query",
        lambda s: _node_route_query(s, llm),
    )
    graph.add_node(
        "retrieve_context",
        lambda s: _node_retrieve_context(s, searcher, reranker),
    )
    graph.add_node(
        "generate_answer",
        lambda s: _node_generate_answer(s, llm),
    )
    graph.add_node(
        "run_sql",
        lambda s: _node_run_sql(s, sql_tool),
    )
    graph.add_node(
        "run_calculator",
        _node_run_calculator,
    )

    # ── edges ──────────────────────────────────────────────────────────────
    graph.set_entry_point("route_query")

    graph.add_conditional_edges(
        "route_query",
        _route_decision,
        {
            "retrieve_context": "retrieve_context",
            "run_sql": "run_sql",
            "run_calculator": "run_calculator",
        },
    )

    graph.add_edge("retrieve_context", "generate_answer")
    graph.add_edge("generate_answer", END)
    graph.add_edge("run_sql", END)
    graph.add_edge("run_calculator", END)

    return graph.compile()


# ── Public entry point ────────────────────────────────────────────────────────

def run_graph(
    query: str,
    searcher,
    reranker,
    llm,
    metadata_filter: Optional[dict] = None,
    sql_tool=None,
) -> RAGState:
    """Run the full RAG graph for a single query.

    Parameters
    ----------
    query:
        The user's question.
    searcher:
        Hybrid searcher instance.
    reranker:
        CrossEncoder reranker (or None).
    llm:
        LLM instance.
    metadata_filter:
        Optional metadata filter dict.
    sql_tool:
        Optional SQLTool instance.

    Returns
    -------
    RAGState
        Final state after graph execution, containing answer and sources.
    """
    compiled = build_graph(llm, searcher, reranker, sql_tool)

    initial_state: RAGState = {
        "query": query,
        "route": "rag",
        "context": [],
        "answer": "",
        "sources": [],
        "metadata_filter": metadata_filter or {},
    }

    result = compiled.invoke(initial_state)
    return result
