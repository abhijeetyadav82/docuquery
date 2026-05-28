# DocuQuery

A RAG (Retrieval-Augmented Generation) system built from scratch — no LangChain, no LlamaIndex. Raw pgvector, sentence-transformers, and Groq.

## How it works

```
User question
      │
      ▼
Embed query          ← sentence-transformers/all-MiniLM-L6-v2 (384-dim)
      │
      ├──── Vector search   ← pgvector ivfflat cosine (top-50 candidates)
      │
      ├──── BM25 search     ← rank_bm25, in-memory index (top-50 candidates)
      │
      └──── RRF fusion      ← Reciprocal Rank Fusion (k=60) → top-25
                  │
                  ▼
     Cross-encoder reranker ← BAAI/bge-reranker-base scores (query, chunk) pairs
                  │
                  ▼
     Top-5 reranked chunks stuffed into prompt
                  │
                  ▼
     Groq llama-3.3-70b-versatile generates answer with citations
                  │
                  ▼
     JSON response: { answer, sources[], mode, strategy, reranked }
```

The pipeline is the standard 5-step RAG loop — Ingest → Query → Retrieve → Augment → Generate — implemented directly with no framework hiding the mechanics.

- **SP3** adds hybrid retrieval: pure vector misses exact-match queries; pure keyword misses semantic ones. RRF fuses both rankings without per-source weight tuning.
- **SP4** adds a two-stage retrieval: a cheap bi-encoder (sentence-transformer) fetches 25 candidates fast; a slower but more accurate cross-encoder (bge-reranker-base) re-scores and re-ranks them. The cross-encoder reads the full (query, chunk) pair together — more accurate than independent embeddings — at the cost of ~1–2s extra latency on 4-core CPU.

## Stack

| Component | Choice | Why |
|---|---|---|
| Vector DB | pgvector (PostgreSQL) | No new service; extends existing Postgres knowledge |
| Embeddings | `all-MiniLM-L6-v2` (384-dim) | Free, runs on CPU, fast |
| LLM | Groq `llama-3.3-70b-versatile` | Free API, low latency |
| API | FastAPI | Clean async, auto docs at `/docs` |
| PDF parsing | pypdf | Lightweight, no Java dependency |

## Prerequisites

- Python 3.10+
- Docker (for pgvector)
- A Groq API key — get one free at [console.groq.com](https://console.groq.com)

## Setup

### 1. Clone and enter the project

```bash
git clone <your-repo-url>
cd docuquery
```

### 2. Start pgvector

```bash
docker compose up -d
```

This runs `pgvector/pgvector:pg16` on port 5432. The `db/init.sql` init script creates the `chunks` table and an ivfflat cosine index automatically on first start.

Verify it's healthy:
```bash
docker compose ps
```

### 3. Create virtualenv and install dependencies

```bash
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# Install CPU-only torch first to avoid a 900MB CUDA download
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

### 4. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and set your Groq API key:

```
GROQ_API_KEY=gsk_...
DATABASE_URL=postgresql://docuquery:docuquery@localhost:5432/docuquery
```

### 5. Download the papers

```bash
python scripts/download_papers.py
```

Downloads 5 arXiv PDFs to `data/pdfs/`:

| Paper | arXiv ID |
|---|---|
| Attention Is All You Need | 1706.03762 |
| RAG — Retrieval-Augmented Generation | 2005.11401 |
| FlashAttention | 2205.14135 |
| LoRA | 2106.09685 |
| Dense Passage Retrieval | 2004.04906 |

### 6. Ingest into pgvector

```bash
python scripts/ingest.py
```

This will:
- Extract text from each PDF page with pypdf
- Chunk into 1000-char segments with 200-char overlap
- Embed each chunk with `all-MiniLM-L6-v2` (downloads ~90MB on first run)
- Write chunks + embeddings to pgvector

Expected output:
```
Loading embedding model sentence-transformers/all-MiniLM-L6-v2 ...
Connecting to database ...
Ingesting attention_is_all_you_need.pdf ... 59 chunks
Ingesting dpr_dense_passage_retrieval.pdf ... 76 chunks
Ingesting flashattention.pdf ... 153 chunks
Ingesting lora.pdf ... 115 chunks
Ingesting rag_retrieval_augmented_generation.pdf ... 96 chunks

Done. 499 chunks total across 5 document(s).
```

To re-ingest a single file:
```bash
python scripts/ingest.py data/pdfs/attention_is_all_you_need.pdf
```

### 7. Start the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The server loads the embedding model on startup (~5 seconds). Once you see `Ready.` it's accepting requests.

Interactive API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

## API

### `POST /query`

Ask a question against the ingested documents.

**Request**
```json
{
  "question": "What is the attention mechanism?",
  "top_k": 5
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `question` | string | required | Natural language question |
| `top_k` | int | 5 | Number of chunks to return |
| `mode` | string | `hybrid` | `vector`, `keyword`, or `hybrid` |
| `strategy` | string | `fixed` | Chunking strategy: `fixed`, `recursive`, `semantic` |
| `rerank` | bool | `true` | Cross-encoder reranking (hybrid top-25 → bge-reranker → top-k) |

**Response**
```json
{
  "answer": "The attention mechanism is self-attention, relating different positions of a single sequence to compute a representation [4].",
  "sources": [
    {
      "document_name": "attention_is_all_you_need",
      "page_num": 2,
      "chunk_text": "In the Transformer this is reduced to a constant number of operations..."
    }
  ],
  "mode": "hybrid",
  "strategy": "fixed",
  "reranked": true
}
```

**Example with curl**
```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How does LoRA reduce trainable parameters?"}' \
  | python3 -m json.tool
```

### `GET /health`

```bash
curl http://localhost:8000/health
# {"status": "ok"}
```

## Project structure

```
docuquery/
├── app/
│   ├── main.py            # FastAPI app — wraps app.pipeline behind /query and /health
│   ├── pipeline.py        # shared retrieve + generate (importable by main.py + eval.py)
│   └── chunkers.py        # fixed / recursive / semantic chunking strategies
├── scripts/
│   ├── download_papers.py # Fetch 5 arXiv PDFs via httpx
│   ├── ingest.py          # PDF → chunks → embeddings → pgvector (--strategy flag)
│   ├── compare_chunking.py # SP2: compare 3 chunking strategies
│   ├── compare_hybrid.py  # SP3: compare vector / keyword / hybrid search modes
│   └── compare_rerank.py  # SP4: compare hybrid with and without reranking
├── evals/                  # SP5: eval package (retrieval metrics, RAGAS, report)
├── eval.py                 # SP5: CLI — python eval.py --config eval_data/configs/baseline.yaml
├── eval_data/
│   ├── qa_set.yaml         # SP5: labeled QA set (you fill this in — 50 questions)
│   └── configs/            # SP5: baseline.yaml, hybrid.yaml, hybrid_rerank.yaml
├── db/
│   ├── init.sql           # Creates chunks table + ivfflat index
│   └── migrate_sp2.sql    # Adds strategy column (run once after SP1)
├── data/
│   └── pdfs/              # Downloaded PDFs (gitignored)
├── docker-compose.yml     # pgvector/pgvector:pg16 container
├── requirements.txt
└── .env                   # GROQ_API_KEY + DATABASE_URL (gitignored)
```

> **Note on BM25 index**: the BM25 index is built in-memory from DB rows at server startup. If you re-ingest after the server is running, restart the server so the index reflects the new chunks.

## Troubleshooting

**`disk quota exceeded` during pip install**
The CUDA version of torch is ~900MB. Install CPU-only torch first:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
If pip cache is already full: `pip cache purge`

**`permission denied` on docker without sudo**
Add yourself to the docker group and start a new shell:
```bash
sudo usermod -aG docker $USER
# log out and back in, then:
docker compose up -d
```

**`No chunks found. Did you run ingest?`**
Run `python scripts/ingest.py` before starting the API.

**Server startup is slow (~30–60s)**
SP4 loads two models at startup: `all-MiniLM-L6-v2` (~90MB) and `BAAI/bge-reranker-base` (~280MB). Both are cached to `~/.cache/huggingface/` after first download. Wait for `Ready.` before sending requests.

**Each query takes 1–2s extra with `rerank=true`**
The cross-encoder scores 25 (query, chunk) pairs sequentially on CPU. This is expected. Pass `"rerank": false` if you need lower latency at the cost of quality.

**Embedding model downloads on every run**
It doesn't — it caches to `~/.cache/huggingface/` after the first download.

## Sub-projects roadmap

| # | Name | Status |
|---|------|--------|
| 1 | Basic RAG end-to-end | ✅ Done |
| 2 | Chunking experimentation (fixed / recursive / semantic) | ✅ Done |
| 3 | Hybrid search (BM25 + vector + RRF) | ✅ Done |
| 4 | Reranking (bge-reranker-base) | ✅ Done |
| 5 | Evaluation pipeline (RAGAS + calibrated judge) | 🚧 Scaffolding done; labels pending |
| 6 | Production polish (streaming, citations, Redis cache) | — |
| 7 | ColBERT v2 via RAGatouille | — |

## Evaluation pipeline (SP5)

The eval CLI runs your labeled questions against the pipeline (using the same `app.pipeline` module as the FastAPI server), computes retrieval metrics (Recall@k, MRR) deterministically, and generation metrics (faithfulness, answer_relevancy, context_precision, context_recall) via RAGAS.

```bash
# Single config
python eval.py --config eval_data/configs/baseline.yaml --runs 3

# All three configs, side-by-side comparison table
python eval.py --compare eval_data/configs/*.yaml --runs 3

# Retrieval metrics only (skip RAGAS / LLM calls)
python eval.py --config eval_data/configs/baseline.yaml --no-ragas
```

Reports land in `eval_reports/<config_name>_<timestamp>.md` (gitignored).

### Workflow

1. **Label 50 questions** in `eval_data/qa_set.yaml` — questions, ground-truth answers, and `gold_chunk_ids` (the chunk IDs in the database that actually contain the answer; find them via SQL on the `chunks` table). Format is documented at the top of the template file.
2. **Run a config**: `python eval.py --config eval_data/configs/baseline.yaml --runs 3` — RAGAS is non-deterministic, so 3 runs gives you mean ± std.
3. **Compare**: `python eval.py --compare eval_data/configs/*.yaml --runs 3` produces a single table with baseline / +hybrid / +hybrid+rerank side-by-side.
4. **Calibrate** (commit B, pending): review predicted answers, write pass/fail + critique labels per config, iterate the RAGAS judge prompt until agreement >90%.

### Judge LLM

Configurable in each config YAML:

| `judge_provider` | LLM used | Cost | Notes |
|---|---|---|---|
| `groq` (default) | `llama-3.3-70b-versatile` | Free | Reuses `GROQ_API_KEY` from `.env` |
| `openai` | `gpt-4o-mini` | Paid | Set `OPENAI_API_KEY`; spec's recommended judge |
