"""Gradio 5.x UI for Agentic RAG.

Three tabs:
  1. Chat          — upload docs, index, chat with hybrid RAG + routing
  2. Chunking Dashboard — compare chunking strategies visually
  3. Evaluation    — run RAGAS evaluation on test questions
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

# Make src importable when running from project root
sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr

from src.config import (
    BM25_WEIGHT,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    FAISS_WEIGHT,
    GROQ_API_KEY,
    GROQ_MODEL,
    INDEXES_DIR,
    RERANK_TOP_K,
    TOP_K,
)

# ── Shared state helpers ──────────────────────────────────────────────────────

def _make_empty_state() -> dict:
    return {
        "faiss": None,
        "bm25": None,
        "hybrid": None,
        "reranker": None,
        "llm": None,
        "sql_tool": None,
        "chunks": [],
        "docs": [],
        "dataframes": {},
        "indexed": False,
    }


def _build_llm(api_key: str) -> Optional[object]:
    if not api_key:
        return None
    try:
        from langchain_groq import ChatGroq
        return ChatGroq(api_key=api_key, model=GROQ_MODEL, temperature=0)
    except Exception:
        return None


# ── Tab 1: Chat helpers ───────────────────────────────────────────────────────

def index_documents(
    files,
    chunking_strategy: str,
    chunk_size: int,
    api_key: str,
    state: dict,
) -> tuple[str, dict]:
    """Load uploaded files, chunk them, and build FAISS + BM25 indexes."""
    import pandas as pd

    from src.ingestion.chunkers import ChunkerFactory
    from src.ingestion.loader import DocumentLoader
    from src.retrieval.bm25_store import BM25Store
    from src.retrieval.hybrid_search import HybridSearcher
    from src.retrieval.reranker import CrossEncoderReranker
    from src.retrieval.vector_store import FAISSStore
    from src.tools.sql_tool import SQLTool

    if state is None:
        state = _make_empty_state()

    if not files:
        return "No files uploaded. Please upload at least one file.", state

    loader = DocumentLoader()
    all_docs = []
    dataframes: dict = {}

    for file_path in files:
        try:
            docs = loader.load(file_path)
            all_docs.extend(docs)
            # Also try to load as DataFrame for SQL tool
            p = Path(file_path)
            if p.suffix.lower() == ".csv":
                dataframes[p.stem] = pd.read_csv(file_path)
            elif p.suffix.lower() in (".xlsx", ".xls"):
                dataframes[p.stem] = pd.read_excel(file_path, engine="openpyxl")
        except Exception as exc:
            return f"Error loading {file_path}: {exc}", state

    if not all_docs:
        return "No text extracted from uploaded files.", state

    # Chunking
    try:
        chunker = ChunkerFactory.get(
            chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=CHUNK_OVERLAP,
        )
        chunks = chunker.split(all_docs)
    except Exception as exc:
        return f"Chunking error: {exc}", state

    # Build indexes
    try:
        faiss_store = FAISSStore(embed_model=EMBED_MODEL)
        faiss_store.build(chunks)
        faiss_store.save(str(INDEXES_DIR / "faiss_index"))
    except Exception as exc:
        return f"FAISS index error: {exc}", state

    try:
        bm25_store = BM25Store()
        bm25_store.build(chunks)
    except Exception as exc:
        return f"BM25 index error: {exc}", state

    hybrid = HybridSearcher(faiss_store, bm25_store)
    reranker = CrossEncoderReranker()
    sql_tool = SQLTool(dataframes)
    llm = _build_llm(api_key or GROQ_API_KEY)

    state.update(
        {
            "faiss": faiss_store,
            "bm25": bm25_store,
            "hybrid": hybrid,
            "reranker": reranker,
            "llm": llm,
            "sql_tool": sql_tool,
            "chunks": chunks,
            "docs": all_docs,
            "dataframes": dataframes,
            "indexed": True,
        }
    )

    return (
        f"Indexed {len(all_docs)} documents into {len(chunks)} chunks "
        f"using '{chunking_strategy}' strategy. "
        f"FAISS + BM25 indexes ready."
        + (
            f" SQL tables: {list(dataframes.keys())}."
            if dataframes
            else ""
        ),
        state,
    )


def chat_respond(
    message: str,
    history: list,
    source_filter: str,
    state: dict,
) -> tuple[list, str]:
    """Process a user message through the RAG graph."""
    from src.graph.rag_graph import run_graph

    if state is None or not state.get("indexed"):
        history = history or []
        history.append(
            (message, "Please upload and index documents first using the 'Index Documents' button.")
        )
        return history, ""

    if not state.get("llm"):
        history = history or []
        history.append(
            (message, "GROQ_API_KEY is not set. Please enter your API key above.")
        )
        return history, ""

    metadata_filter = {}
    if source_filter and source_filter.strip():
        metadata_filter["file_name"] = source_filter.strip()

    try:
        result = run_graph(
            query=message,
            searcher=state["hybrid"],
            reranker=state["reranker"],
            llm=state["llm"],
            metadata_filter=metadata_filter or None,
            sql_tool=state.get("sql_tool"),
        )
        answer = result.get("answer", "No answer generated.")
        sources = result.get("sources", [])
        route = result.get("route", "rag")

        # Format response with metadata
        unique_sources = list(dict.fromkeys(sources))
        meta_line = f"\n\n---\n**Route:** `{route}` | **Sources:** {', '.join(unique_sources) if unique_sources else 'none'}"
        full_answer = answer + meta_line
    except Exception as exc:
        full_answer = f"Error: {exc}"

    history = history or []
    history.append((message, full_answer))
    return history, ""


# ── Tab 2: Dashboard helpers ──────────────────────────────────────────────────

def run_chunking_comparison(
    files,
    chunk_size: int,
    state: dict,
) -> tuple:
    """Compare all three chunking strategies and return metrics table + plots."""
    import pandas as pd

    from src.dashboard.metrics import compute_chunking_metrics
    from src.ingestion.chunkers import ChunkerFactory
    from src.ingestion.loader import DocumentLoader

    if not files:
        empty_df = pd.DataFrame()
        return empty_df, None, None, "Upload files to compare chunking strategies."

    loader = DocumentLoader()
    all_docs = []
    for file_path in files:
        try:
            all_docs.extend(loader.load(file_path))
        except Exception:
            pass

    if not all_docs:
        return pd.DataFrame(), None, None, "No text could be extracted."

    strategies = ["recursive", "semantic", "parent_child"]
    chunks_dict: dict[str, list] = {}
    for strat in strategies:
        try:
            chunker = ChunkerFactory.get(strat, chunk_size=chunk_size, chunk_overlap=CHUNK_OVERLAP)
            chunks_dict[strat] = chunker.split(all_docs)
        except Exception as exc:
            chunks_dict[strat] = []

    metrics_df = compute_chunking_metrics(all_docs, chunks_dict)

    # Build chart data
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        strategies_labels = metrics_df["strategy"].tolist()
        x = np.arange(len(strategies_labels))
        width = 0.35

        # Chart 1: num_chunks
        fig1, ax1 = plt.subplots(figsize=(7, 4))
        bars1 = ax1.bar(x, metrics_df["num_chunks"].tolist(), color=["#4C78A8", "#F58518", "#E45756"])
        ax1.set_xticks(x)
        ax1.set_xticklabels(strategies_labels)
        ax1.set_ylabel("Number of Chunks")
        ax1.set_title("Chunks per Strategy")
        ax1.bar_label(bars1, padding=2)
        fig1.tight_layout()

        # Chart 2: avg_chunk_size
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        bars2 = ax2.bar(x, metrics_df["avg_chunk_size"].tolist(), color=["#4C78A8", "#F58518", "#E45756"])
        ax2.set_xticks(x)
        ax2.set_xticklabels(strategies_labels)
        ax2.set_ylabel("Avg Chunk Size (chars)")
        ax2.set_title("Average Chunk Size per Strategy")
        ax2.bar_label(bars2, padding=2, fmt="%.0f")
        fig2.tight_layout()

        status = f"Compared {len(strategies)} strategies on {len(all_docs)} documents, {sum(len(v) for v in chunks_dict.values())} total chunks."
        return metrics_df, fig1, fig2, status
    except Exception as exc:
        return metrics_df, None, None, f"Metrics computed. Chart error: {exc}"


# ── Tab 3: Evaluation helpers ─────────────────────────────────────────────────

def run_evaluation(
    questions_text: str,
    api_key: str,
    state: dict,
    progress=gr.Progress(),
) -> tuple[str, "pd.DataFrame"]:
    """Run RAGAS evaluation on test questions."""
    import pandas as pd

    from src.evaluation.ragas_eval import RAGASEvaluator

    if not questions_text or not questions_text.strip():
        return "Enter at least one question.", pd.DataFrame()

    questions = [q.strip() for q in questions_text.strip().splitlines() if q.strip()]
    if not questions:
        return "No valid questions found.", pd.DataFrame()

    effective_key = api_key.strip() if api_key else GROQ_API_KEY

    if state is None or not state.get("indexed"):
        return (
            "Documents not indexed. Please go to the Chat tab and index documents first.",
            pd.DataFrame(),
        )

    progress(0.1, desc="Generating answers...")
    answers = []
    contexts_list = []

    hybrid = state.get("hybrid")
    reranker = state.get("reranker")
    llm = state.get("llm") or _build_llm(effective_key)

    for i, q in enumerate(questions):
        progress((i + 1) / len(questions) * 0.7 + 0.1, desc=f"Processing: {q[:40]}...")
        try:
            from src.graph.rag_graph import run_graph

            result = run_graph(
                query=q,
                searcher=hybrid,
                reranker=reranker,
                llm=llm,
                sql_tool=state.get("sql_tool"),
            )
            answers.append(result.get("answer", ""))
            contexts_list.append(result.get("context", []))
        except Exception as exc:
            answers.append(f"Error: {exc}")
            contexts_list.append([])

    progress(0.85, desc="Running RAGAS evaluation...")
    evaluator = RAGASEvaluator(groq_api_key=effective_key)
    scores = evaluator.evaluate(questions, answers, contexts_list)

    progress(1.0, desc="Done.")

    # Build results DataFrame
    rows = []
    for q, a, ctx in zip(questions, answers, contexts_list):
        rows.append(
            {
                "question": q,
                "answer": a[:120] + "..." if len(a) > 120 else a,
                "num_contexts": len(ctx),
            }
        )
    results_df = pd.DataFrame(rows)

    score_text = (
        f"**Faithfulness:** {scores.get('faithfulness', 'N/A'):.4f}   "
        f"**Answer Relevancy:** {scores.get('answer_relevancy', 'N/A'):.4f}   "
        f"**Context Precision:** {scores.get('context_precision', 'N/A'):.4f}   "
        f"_(samples: {scores.get('num_samples', len(questions))})_"
    )
    if "note" in scores:
        score_text += f"\n\n> {scores['note']}"

    return score_text, results_df


# ── Build UI ──────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    """Construct and return the full Gradio Blocks application."""

    with gr.Blocks(
        title="Agentic RAG",
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="indigo"),
        css="""
        .footer {text-align: center; color: #666; font-size: 0.85em; padding: 8px;}
        .status-box {background: #f0f4ff; border-radius: 8px; padding: 10px;}
        """,
    ) as demo:

        # ── shared state ──────────────────────────────────────────────────
        app_state = gr.State(_make_empty_state())

        # ── header ────────────────────────────────────────────────────────
        gr.Markdown(
            """
# Agentic RAG System
**Hybrid Retrieval (FAISS + BM25 + RRF) · CrossEncoder Reranking · LangGraph Routing · RAGAS Evaluation**

> Upload documents, index them, and start chatting. The system automatically routes queries to RAG, SQL, or Calculator.
"""
        )

        with gr.Tabs():

            # ── Tab 1: Chat ───────────────────────────────────────────────
            with gr.TabItem("Chat"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=280):
                        gr.Markdown("### Document Ingestion")
                        file_upload = gr.File(
                            label="Upload Documents",
                            file_count="multiple",
                            file_types=[".txt", ".csv", ".pdf", ".xlsx", ".json"],
                        )
                        chunking_strategy = gr.Dropdown(
                            choices=["recursive", "semantic", "parent_child"],
                            value="recursive",
                            label="Chunking Strategy",
                        )
                        chunk_size_slider = gr.Slider(
                            minimum=128,
                            maximum=1024,
                            value=512,
                            step=64,
                            label="Chunk Size (chars)",
                        )
                        api_key_input = gr.Textbox(
                            label="Groq API Key",
                            placeholder="gsk_... (or set GROQ_API_KEY in .env)",
                            type="password",
                            value=GROQ_API_KEY,
                        )
                        index_btn = gr.Button("Index Documents", variant="primary")
                        index_status = gr.Textbox(
                            label="Index Status",
                            interactive=False,
                            lines=2,
                        )

                        gr.Markdown("### Filters")
                        source_filter = gr.Textbox(
                            label="Filter by File Name (optional)",
                            placeholder="e.g. engineering_notes",
                        )

                    with gr.Column(scale=3):
                        gr.Markdown("### Chat")
                        chatbot = gr.Chatbot(height=480, label="Agentic RAG Chat")
                        with gr.Row():
                            msg_input = gr.Textbox(
                                placeholder="Ask a question about your documents...",
                                label="",
                                scale=5,
                                show_label=False,
                            )
                            send_btn = gr.Button("Send", variant="primary", scale=1)

                        gr.Examples(
                            examples=[
                                ["What is ETL and how does it relate to data pipelines?"],
                                ["What is the average records_processed in the pipeline metrics?"],
                                ["What is 15 * 8 + 42?"],
                                ["Explain the microservices architecture pattern."],
                            ],
                            inputs=msg_input,
                        )

                # ── event handlers: Chat ──────────────────────────────────
                index_btn.click(
                    fn=index_documents,
                    inputs=[
                        file_upload,
                        chunking_strategy,
                        chunk_size_slider,
                        api_key_input,
                        app_state,
                    ],
                    outputs=[index_status, app_state],
                )

                def _submit(msg, hist, sf, st):
                    return chat_respond(msg, hist, sf, st)

                send_btn.click(
                    fn=_submit,
                    inputs=[msg_input, chatbot, source_filter, app_state],
                    outputs=[chatbot, msg_input],
                )
                msg_input.submit(
                    fn=_submit,
                    inputs=[msg_input, chatbot, source_filter, app_state],
                    outputs=[chatbot, msg_input],
                )

            # ── Tab 2: Chunking Dashboard ─────────────────────────────────
            with gr.TabItem("Chunking Dashboard"):
                gr.Markdown(
                    "### Chunking Strategy Comparison\n"
                    "Compare the three chunking strategies on the same document set."
                )
                with gr.Row():
                    dash_files = gr.File(
                        label="Upload Documents",
                        file_count="multiple",
                        file_types=[".txt", ".csv", ".pdf", ".xlsx", ".json"],
                        scale=2,
                    )
                    dash_chunk_size = gr.Slider(
                        minimum=128,
                        maximum=1024,
                        value=512,
                        step=64,
                        label="Chunk Size",
                        scale=1,
                    )
                    compare_btn = gr.Button("Run Comparison", variant="primary", scale=1)

                dash_status = gr.Textbox(label="Status", interactive=False)
                metrics_table = gr.Dataframe(label="Metrics per Strategy", interactive=False)

                with gr.Row():
                    chart_chunks = gr.Plot(label="Number of Chunks per Strategy")
                    chart_sizes = gr.Plot(label="Average Chunk Size per Strategy")

                compare_btn.click(
                    fn=run_chunking_comparison,
                    inputs=[dash_files, dash_chunk_size, app_state],
                    outputs=[metrics_table, chart_chunks, chart_sizes, dash_status],
                )

            # ── Tab 3: Evaluation ─────────────────────────────────────────
            with gr.TabItem("Evaluation"):
                gr.Markdown(
                    "### RAGAS Evaluation\n"
                    "Evaluate the RAG pipeline on a set of test questions. "
                    "Requires documents to be indexed in the Chat tab."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        eval_questions = gr.Textbox(
                            label="Test Questions (one per line)",
                            placeholder=(
                                "What is Apache Kafka?\n"
                                "What are the main components of a data pipeline?\n"
                                "Explain event-driven architecture."
                            ),
                            lines=8,
                        )
                        eval_api_key = gr.Textbox(
                            label="Groq API Key",
                            placeholder="gsk_...",
                            type="password",
                            value=GROQ_API_KEY,
                        )
                        eval_btn = gr.Button("Run RAGAS Evaluation", variant="primary")

                    with gr.Column(scale=2):
                        eval_scores = gr.Markdown(label="RAGAS Scores")
                        eval_table = gr.Dataframe(
                            label="Per-Question Results",
                            interactive=False,
                        )

                eval_btn.click(
                    fn=run_evaluation,
                    inputs=[eval_questions, eval_api_key, app_state],
                    outputs=[eval_scores, eval_table],
                )

        # ── footer ────────────────────────────────────────────────────────
        gr.Markdown(
            "<div class='footer'>Agentic RAG · Hybrid FAISS+BM25 · LangGraph · RAGAS · Groq llama-3.3-70b</div>"
        )

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        share=False,
        show_error=True,
    )
