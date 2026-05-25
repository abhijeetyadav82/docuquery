# DocuQuery

RAG system built from scratch — no LangChain, no LlamaIndex.

## Stack
- **Vector DB**: pgvector (PostgreSQL)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim)
- **LLM**: Groq `llama-3.3-70b-versatile`
- **API**: FastAPI

## Setup

```bash
# 1. Start pgvector
docker compose up -d

# 2. Create venv and install
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 3. Copy env
cp .env.example .env   # add your GROQ_API_KEY

# 4. Download papers
python scripts/download_papers.py

# 5. Ingest
python scripts/ingest.py

# 6. Start API
uvicorn app.main:app --reload
```

## Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the attention mechanism?"}'
```

## Sub-Projects

| # | Name | Status |
|---|------|--------|
| 1 | Basic RAG end-to-end | ✅ |
| 2 | Chunking experimentation | — |
| 3 | Hybrid search | — |
| 4 | Reranking | — |
| 5 | Evaluation pipeline | — |
| 6 | Production polish | — |
| 7 | ColBERT v2 | — |
