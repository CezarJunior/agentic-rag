[English](./README.md) · **Português**

# Agentic RAG

> Um sistema de Retrieval-Augmented Generation agnóstico e de nível produção, com busca híbrida, reranking com CrossEncoder, roteamento de queries via LangGraph e avaliação com RAGAS — usando apenas serviços gratuitos.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2-green.svg)](https://github.com/langchain-ai/langgraph)
[![Groq](https://img.shields.io/badge/LLM-Groq%20llama--3.3--70b-orange.svg)](https://groq.com)
[![Gradio](https://img.shields.io/badge/UI-Gradio%205-yellow.svg)](https://gradio.app)

---

## Arquitetura

```
┌─────────────────────────────────────────────────────────────────┐
│                        Interface Gradio 5                       │
│   Aba 1: Chat  │  Aba 2: Dashboard Chunking  │  Aba 3: RAGAS   │
└────────────────────────────┬────────────────────────────────────┘
                             │ query
                    ┌────────▼────────┐
                    │   LangGraph     │
                    │  route_query    │  ← Groq llama-3.3-70b
                    └────────┬────────┘
           ┌─────────────────┼───────────────────┐
           │ rag             │ sql               │ calculator
  ┌────────▼────────┐  ┌─────▼──────┐  ┌────────▼────────┐
  │  Busca Híbrida  │  │  SQL Tool  │  │  Calculadora    │
  │  FAISS + BM25   │  │  (pandas)  │  │ (numexpr/AST)   │
  │  Fusão RRF      │  └─────┬──────┘  └────────┬────────┘
  └────────┬────────┘        │                  │
           │                 └──────────┬────────┘
  ┌────────▼────────┐                  │
  │  CrossEncoder   │                  │
  │  Reranker       │                  │
  └────────┬────────┘                  │
           │                           │
  ┌────────▼────────┐                  │
  │  Gera Resposta  │                  │
  │  (Groq LLM)     │                  │
  └────────┬────────┘                  │
           └──────────────┬────────────┘
                          │
                    Resposta Final
```

---

## Funcionalidades

| Funcionalidade | Detalhes |
|---|---|
| **Ingestão Multi-formato** | TXT, CSV, JSON, PDF (pypdf), Excel (openpyxl) |
| **Estratégias de Chunking** | Recursivo, Semântico, Parent-Child |
| **Recuperação Densa** | FAISS com embeddings BGE-small locais (sem API key) |
| **Recuperação Esparsa** | BM25 (rank-bm25) com tokenização por espaços |
| **Fusão Híbrida** | Reciprocal Rank Fusion (RRF, k=60) |
| **Reranking** | CrossEncoder (ms-marco-MiniLM-L-6-v2, local) |
| **Roteamento de Queries** | LangGraph StateGraph → RAG / SQL / Calculadora |
| **LLM** | Groq llama-3.3-70b-versatile (gratuito) |
| **Avaliação** | RAGAS: faithfulness, answer_relevancy, context_precision |
| **Interface** | Gradio 5 com 3 abas: Chat, Dashboard, Avaliação |
| **Custo** | R$0 — modelos locais + Groq free tier |

---

## Início Rápido

### 1. Clonar e instalar

```bash
git clone https://github.com/youruser/agentic-rag.git
cd agentic-rag
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configurar a chave Groq

```bash
cp .env.example .env
# Edite .env e defina GROQ_API_KEY=gsk_...
```

Obtenha uma chave gratuita em [console.groq.com](https://console.groq.com).

### 3. Iniciar o aplicativo

```bash
python app.py
# ou
make app
```

Acesse [http://localhost:7860](http://localhost:7860).

### 4. Executar testes

```bash
make test
```

---

## Estrutura do Projeto

```
agentic-rag/
├── app.py                        # Interface Gradio (3 abas)
├── requirements.txt
├── Makefile
├── Dockerfile
├── .env.example
├── data/
│   └── samples/                  # Arquivos TXT + CSV de exemplo
├── indexes/                      # Índice FAISS (no .gitignore)
├── src/
│   ├── config.py                 # Configuração centralizada
│   ├── ingestion/
│   │   ├── loader.py             # Loader multi-formato
│   │   └── chunkers.py           # Recursivo, Semântico, ParentChild
│   ├── retrieval/
│   │   ├── vector_store.py       # Wrapper FAISS
│   │   ├── bm25_store.py         # Wrapper BM25Okapi
│   │   ├── hybrid_search.py      # Fusão RRF
│   │   └── reranker.py           # Reranker CrossEncoder
│   ├── graph/
│   │   └── rag_graph.py          # LangGraph StateGraph
│   ├── tools/
│   │   ├── sql_tool.py           # Ferramenta de consulta pandas
│   │   └── calculator_tool.py    # Avaliador matemático seguro
│   ├── evaluation/
│   │   └── ragas_eval.py         # Wrapper RAGAS
│   └── dashboard/
│       └── metrics.py            # Métricas de chunking e recuperação
├── tests/                        # Suite pytest (4 arquivos)
└── notebooks/                    # Notebooks Jupyter exploratórios
```

---

## Como Cada Componente Funciona

### Busca Híbrida + RRF

Os recuperadores denso (FAISS) e esparso (BM25) produzem listas ranqueadas independentes. O Reciprocal Rank Fusion combina os resultados:

```
score(doc) = Σ  peso_r / (rank(doc, r) + 60)
```

A constante `k=60` evita que documentos top-ranked dominem demais. Pesos padrão: FAISS 0.6, BM25 0.4.

### Roteamento LangGraph

O nó `route_query` envia a query ao Groq com um prompt de classificação. O LLM retorna `rag`, `sql` ou `calculator`. Uma aresta condicional no StateGraph direciona a execução:

- **rag**: busca híbrida → reranking CrossEncoder → geração Groq
- **sql**: ferramenta de consulta estruturada com pandas
- **calculator**: avaliador matemático seguro (AST/numexpr)

### Reranking com CrossEncoder

Após a recuperação híbrida retornar `top_k=5` candidatos, o CrossEncoder pontua cada par `(query, documento)` conjuntamente, alcançando maior precisão que similaridade bi-encoder.

### Avaliação RAGAS

O RAGAS calcula três métricas por amostra:

| Métrica | Mede |
|---|---|
| faithfulness | A resposta está fundamentada no contexto recuperado? |
| answer_relevancy | A resposta aborda a pergunta? |
| context_precision | O contexto contém informações úteis? |

Usa pontuações simuladas se `GROQ_API_KEY` não estiver configurado.

---

## Docker

```bash
docker build -t agentic-rag .
docker run -p 7860:7860 -e GROQ_API_KEY=gsk_... agentic-rag
```

---

## Comandos Make

| Alvo | Descrição |
|---|---|
| `make install` | Instalar dependências |
| `make index` | Indexar dados de exemplo |
| `make app` | Iniciar interface Gradio |
| `make test` | Executar testes com cobertura |
| `make eval` | Avaliação RAGAS rápida |
| `make clean` | Remover artefatos de build |
