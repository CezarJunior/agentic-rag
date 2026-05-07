---
title: Agentic RAG
emoji: 🔍
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: "5.29.0"
app_file: app.py
pinned: false
python_version: "3.10"
---

**English** · [Português](./README.pt.md)

# Agentic RAG

> A production-grade Agentic Retrieval-Augmented Generation system featuring hybrid search, CrossEncoder reranking, LangGraph query routing, and RAGAS evaluation — powered entirely by free services.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2-green.svg)](https://github.com/langchain-ai/langgraph)
[![Groq](https://img.shields.io/badge/LLM-Groq%20llama--3.3--70b-orange.svg)](https://groq.com)
[![Gradio](https://img.shields.io/badge/UI-Gradio%205-yellow.svg)](https://gradio.app)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Gradio 5 UI                              │
│   Tab 1: Chat  │  Tab 2: Chunking Dashboard  │  Tab 3: RAGAS   │
└────────────────────────────┬────────────────────────────────────┘
                             │ query
                    ┌────────▼────────┐
                    │  LangGraph      │
                    │  route_query    │  ← Groq llama-3.3-70b
                    └────────┬────────┘
           ┌─────────────────┼───────────────────┐
           │ rag             │ sql               │ calculator
  ┌────────▼────────┐  ┌─────▼──────┐  ┌────────▼────────┐
  │ Hybrid Search   │  │  SQL Tool  │  │  Calculator     │
  │ FAISS + BM25    │  │  (pandas)  │  │  (numexpr/AST)  │
  │ RRF Fusion      │  └─────┬──────┘  └────────┬────────┘
  └────────┬────────┘        │                  │
           │                 └──────────┬────────┘
  ┌────────▼────────┐                  │
  │  CrossEncoder   │                  │
  │  Reranker       │                  │
  └────────┬────────┘                  │
           │                           │
  ┌────────▼────────┐                  │
  │  Generate Answer│                  │
  │  (Groq LLM)     │                  │
  └────────┬────────┘                  │
           └──────────────┬────────────┘
                          │
                     Final Answer
```

---

## Features

| Feature | Details |
|---|---|
| **Multi-format Ingestion** | TXT, CSV, JSON, PDF (pypdf), Excel (openpyxl) |
| **Chunking Strategies** | Recursive, Semantic (embedding-aware), Parent-Child |
| **Dense Retrieval** | FAISS with local BGE-small embeddings (no API key) |
| **Sparse Retrieval** | BM25 (rank-bm25) with whitespace tokenization |
| **Hybrid Fusion** | Reciprocal Rank Fusion (RRF, k=60) |
| **Reranking** | CrossEncoder (ms-marco-MiniLM-L-6-v2, local) |
| **Query Routing** | LangGraph StateGraph → RAG / SQL / Calculator |
| **LLM** | Groq llama-3.3-70b-versatile (free tier) |
| **Evaluation** | RAGAS: faithfulness, answer_relevancy, context_precision |
| **UI** | Gradio 5 with 3 tabs: Chat, Dashboard, Evaluation |
| **Cost** | $0 — all models run locally or use Groq free tier |

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/youruser/agentic-rag.git
cd agentic-rag
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set your Groq API key

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_...
```

Get a free key at [console.groq.com](https://console.groq.com).

### 3. Launch the app

```bash
python app.py
# or
make app
```

Open [http://localhost:7860](http://localhost:7860).

### 4. Run tests

```bash
make test
```

---

## Project Structure

```
agentic-rag/
├── app.py                        # Gradio UI (3 tabs)
├── requirements.txt
├── Makefile
├── Dockerfile
├── .env.example
├── data/
│   └── samples/                  # Demo TXT + CSV files
├── indexes/                      # FAISS index (gitignored)
├── src/
│   ├── config.py                 # Centralised config + path setup
│   ├── ingestion/
│   │   ├── loader.py             # Multi-format document loader
│   │   └── chunkers.py           # Recursive, Semantic, ParentChild
│   ├── retrieval/
│   │   ├── vector_store.py       # FAISS wrapper
│   │   ├── bm25_store.py         # BM25Okapi wrapper
│   │   ├── hybrid_search.py      # RRF fusion
│   │   └── reranker.py           # CrossEncoder reranker
│   ├── graph/
│   │   └── rag_graph.py          # LangGraph StateGraph
│   ├── tools/
│   │   ├── sql_tool.py           # Pandas structured query tool
│   │   └── calculator_tool.py    # Safe math evaluator
│   ├── evaluation/
│   │   └── ragas_eval.py         # RAGAS wrapper
│   └── dashboard/
│       └── metrics.py            # Chunking & retrieval metrics
├── tests/                        # pytest suite (4 test files)
└── notebooks/                    # Jupyter exploration notebooks
```

---

## How Each Component Works

### Hybrid Search + RRF

Dense (FAISS) and sparse (BM25) retrievers each produce a ranked list of candidates. Reciprocal Rank Fusion merges them:

```
score(doc) = Σ  weight_r / (rank(doc, r) + 60)
```

The constant `k=60` prevents high-ranked documents from dominating. Default weights: FAISS 0.6, BM25 0.4.

### LangGraph Routing

The `route_query` node sends the query to Groq with a classification prompt. The LLM returns one of `rag`, `sql`, or `calculator`. A conditional edge in the StateGraph directs execution to the appropriate node:

- **rag**: hybrid search → CrossEncoder reranking → Groq generation
- **sql**: pandas-based structured query tool
- **calculator**: safe AST/numexpr math evaluator

### CrossEncoder Reranking

After hybrid retrieval returns `top_k=5` candidates, the CrossEncoder scores each `(query, document)` pair jointly, achieving higher precision than bi-encoder similarity at the cost of some latency.

### RAGAS Evaluation

RAGAS computes three metrics per sample:

| Metric | Measures |
|---|---|
| faithfulness | Is the answer grounded in the retrieved context? |
| answer_relevancy | Does the answer address the question? |
| context_precision | Does the context contain useful information? |

Falls back to mock scores if `GROQ_API_KEY` is not set, so the app never crashes.

---

## Docker

```bash
docker build -t agentic-rag .
docker run -p 7860:7860 -e GROQ_API_KEY=gsk_... agentic-rag
```

---

## Make Targets

| Target | Description |
|---|---|
| `make install` | Install all dependencies |
| `make index` | Index sample data |
| `make app` | Launch Gradio UI |
| `make test` | Run tests with coverage |
| `make eval` | Quick RAGAS evaluation |
| `make clean` | Remove build artifacts |
