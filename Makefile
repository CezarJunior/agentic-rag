.PHONY: install index app test eval clean help

PYTHON ?= python
PIP    ?= pip

# ── Setup ─────────────────────────────────────────────────────────────────────
install:          ## Install all Python dependencies
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

# ── Index sample data ─────────────────────────────────────────────────────────
index:            ## Build FAISS + BM25 indexes from sample data
	$(PYTHON) -c "\
import sys; sys.path.insert(0, '.'); \
from src.ingestion.loader import DocumentLoader; \
from src.ingestion.chunkers import ChunkerFactory; \
from src.retrieval.vector_store import FAISSStore; \
from src.retrieval.bm25_store import BM25Store; \
from src.config import INDEXES_DIR, SAMPLES_DIR; \
import glob, os; \
loader = DocumentLoader(); \
docs = []; \
[docs.extend(loader.load(f)) for f in glob.glob(str(SAMPLES_DIR / '*'))]; \
print(f'Loaded {len(docs)} documents'); \
chunker = ChunkerFactory.get('recursive'); \
chunks = chunker.split(docs); \
print(f'Created {len(chunks)} chunks'); \
fs = FAISSStore(); fs.build(chunks); fs.save(str(INDEXES_DIR / 'faiss_index')); \
bm = BM25Store(); bm.build(chunks); \
print('Indexes built successfully'); \
"

# ── Launch UI ─────────────────────────────────────────────────────────────────
app:              ## Launch the Gradio UI
	$(PYTHON) app.py

# ── Tests ─────────────────────────────────────────────────────────────────────
test:             ## Run the test suite with coverage
	pytest

test-fast:        ## Run tests without coverage (faster)
	pytest --no-cov -q

# ── Evaluation ────────────────────────────────────────────────────────────────
eval:             ## Run a quick RAGAS evaluation on sample questions
	$(PYTHON) -c "\
import sys; sys.path.insert(0, '.'); \
from src.evaluation.ragas_eval import RAGASEvaluator; \
ev = RAGASEvaluator(); \
scores = ev.evaluate( \
    questions=['What is ETL?', 'What is Apache Kafka?'], \
    answers=['ETL means Extract Transform Load.', 'Kafka is a streaming platform.'], \
    contexts=[['ETL is a data integration pattern.'], ['Kafka enables event streaming.']], \
); \
print('RAGAS Scores:', scores); \
"

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:            ## Remove build artifacts, caches, and generated indexes
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache htmlcov .coverage
	rm -rf indexes/faiss_index
	@echo "Clean complete."

# ── Help ──────────────────────────────────────────────────────────────────────
help:             ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'
