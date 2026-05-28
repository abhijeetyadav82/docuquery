# DocuQuery

A RAG (Retrieval-Augmented Generation) system built from scratch — no LangChain, no LlamaIndex. Raw pgvector, sentence-transformers, and Groq.

## How it works

```
                          POST /query  (or /query/stream)
                                 │
                                 ▼
                  ┌─────────── Embed query (cache-checked) ──────────┐
                  │   sentence-transformers/all-MiniLM-L6-v2 (384)   │
                  │   ↳ Redis embedding cache: sha256(q) → vec       │
                  └──────────────────────────┬──────────────────────┘
                                             │
                  ┌─────────── Semantic response cache ─────────────┐
                  │   if cosine(q_emb, cached_q) ≥ 0.92 AND          │
                  │      same (mode, strategy, rerank) → serve hit   │
                  └──────────────────────────┬──────────────────────┘
                                       miss  │
                                             ▼
                            ┌──────── Hybrid retrieval ────────┐
                            │  pgvector top-50 + BM25 top-50    │
                            │       │              │            │
                            │       └──── RRF (k=60) ──────────┐│
                            │                                  ▼│
                            │            top-25 candidates      │
                            │                  │                │
                            │                  ▼                │
                            │  Cross-encoder: bge-reranker-base │
                            │      scores (query, chunk) pairs  │
                            │                  │                │
                            │                  ▼                │
                            │             top-5 chunks          │
                            └──────────────────┬───────────────-┘
                                               ▼
                          Versioned prompt (prompts/answer_v1.txt)
                          ↳ logged on response as `prompt_version`
                                               │
                                               ▼
                          Groq llama-3.3-70b-versatile (streaming)
                                               │
                                               ▼
                Parse [N] citations from answer →
                cited_ids (valid) + invalid_citations (hallucinated)
                                               │
                                               ▼
                  Response (JSON or SSE stream) + cache write
```

The pipeline is the standard 5-step RAG loop — Ingest → Query → Retrieve → Augment → Generate — implemented directly with no framework hiding the mechanics.

- **SP3** adds hybrid retrieval: pure vector misses exact-match queries; pure keyword misses semantic ones. RRF fuses both rankings without per-source weight tuning.
- **SP4** adds a two-stage retrieval: a cheap bi-encoder fetches 25 candidates fast; a slower but more accurate cross-encoder (bge-reranker-base) re-scores and re-ranks them.
- **SP5** adds an eval pipeline (retrieval recall@k/MRR + RAGAS faithfulness/answer_relevancy/context_precision/context_recall) with a CLI for side-by-side config comparison.
- **SP6** adds production polish: streaming responses (SSE), explicit citation parsing with hallucination detection, Redis caches (embedding + semantic response), prompt versioning, and a `/stats` endpoint for cache hit rate.

## Stack

| Component | Choice | Why |
|---|---|---|
| Vector DB | pgvector (PostgreSQL) | No new service; extends existing Postgres knowledge |
| Embeddings | `all-MiniLM-L6-v2` (384-dim) | Free, runs on CPU, fast |
| Reranker | `BAAI/bge-reranker-base` | Free cross-encoder; ~280MB |
| LLM | Groq `llama-3.3-70b-versatile` | Free API, low latency, supports streaming |
| Cache | Redis 7 | Embedding cache + semantic response cache |
| Eval | RAGAS + Groq judge | Operating the standard tool > hand-rolling |
| API | FastAPI | SSE streaming via StreamingResponse |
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

### 2. Start pgvector + Redis

```bash
docker compose up -d
```

This runs two services:
- `pgvector/pgvector:pg16` on port 5432 — vector store. The `db/init.sql` init script creates the `chunks` table and an ivfflat cosine index automatically on first start.
- `redis:7-alpine` on port 6379 — embedding + semantic response cache (SP6). The app degrades gracefully to a no-op cache if Redis is unreachable.

Verify both are healthy:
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
  "answer": "The attention mechanism is self-attention [1], relating different positions of a single sequence [4].",
  "sources": [
    {
      "citation_id": 1,
      "document_name": "attention_is_all_you_need",
      "page_num": 2,
      "chunk_text": "In the Transformer this is reduced to a constant number of operations..."
    }
  ],
  "cited_ids": [1, 4],
  "invalid_citations": [],
  "mode": "hybrid",
  "strategy": "fixed",
  "reranked": true,
  "prompt_version": "answer_v1@2e88bf096170",
  "cache_hit": false,
  "cached_similarity": null
}
```

`invalid_citations` lists IDs the LLM cited that don't correspond to any retrieved chunk (e.g. `[7]` when only 5 chunks were passed). These are surfaced rather than silently dropped — they're a hallucination signal.

### `POST /query/stream`

Same input as `/query`, but the response is a Server-Sent Events (SSE) stream:

| Event | Payload |
|---|---|
| `meta` | sources, mode, strategy, reranked, prompt_version, cache_hit, cached_similarity (once, before tokens) |
| `token` | `{ "token": "<text chunk>" }` (one per Groq stream delta) |
| `final` | `{ "cited_ids": [...], "invalid_citations": [...] }` (once, after generation completes) |
| `error` | `{ "detail": "..." }` (only on failure) |

```bash
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What is LoRA?"}'
```

### `GET /stats`

Returns the cache hit rate and current prompt version. Useful for the README's cache-hit-rate chart:

```bash
curl -s http://localhost:8000/stats | python3 -m json.tool
```
```json
{
  "cache": {
    "available": true,
    "hits": 12,
    "misses": 41,
    "hit_rate": 0.2264,
    "cached_entries": 41,
    "threshold": 0.92
  },
  "prompt_version": "answer_v1@2e88bf096170",
  "llm_model": "llama-3.3-70b-versatile"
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
│   ├── main.py            # FastAPI app — /query, /query/stream, /stats, /health
│   ├── pipeline.py        # shared retrieve + build_prompt + generate (used by main.py + eval.py)
│   ├── chunkers.py        # fixed / recursive / semantic chunking strategies
│   ├── prompts.py         # SP6: prompt loader + content-addressable version hash
│   └── cache.py           # SP6: EmbeddingCache + SemanticCache (Redis-backed) with NullCache fallback
├── prompts/
│   └── answer_v1.txt      # SP6: versioned prompt template (add answer_v2.txt to roll a new version)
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
│   └── configs/            # SP5+SP7: baseline / hybrid / hybrid_rerank / colbert
├── colbert_server/         # SP7: ColBERT sidecar (Python 3.12 venv)
│   ├── README.md           #      setup, build, run, caveats
│   ├── build_index.py      #      pull chunks → ragatouille index
│   └── server.py           #      FastAPI :8001, POST /search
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

**Redis warnings on startup (`redis: unavailable ...`)**
The cache layer is optional. If Redis isn't running, the server prints a warning and uses a no-op cache. Bring up Redis with `docker compose up -d redis`.

**Cache hit_rate looks too low / always 0**
The semantic cache only hits when (a) a new query is ≥ 0.92 cosine similar to a prior one AND (b) the `(mode, strategy, rerank)` tuple matches exactly. Different rerank flags don't share cache. Send the same question twice with default params to verify; subsequent identical queries should return `cache_hit: true` with `cached_similarity` close to 1.0.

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
| 6 | Production polish (streaming, citations, Redis cache, prompt versioning) | ✅ Done |
| 7 | ColBERT v2 via RAGatouille | ✅ Done via sidecar (Python 3.12 venv — see `colbert_server/README.md`) |

## Production polish (SP6)

### Streaming
The new `/query/stream` endpoint streams tokens via SSE as Groq generates them. The `final` event delivers `cited_ids` and `invalid_citations` after generation completes.

<!-- TODO: paste streaming-demo.gif here once recorded with asciinema or VHS -->

### Citations with hallucination detection
- Each retrieved chunk gets a `citation_id` (1-indexed) included in the prompt.
- The LLM is instructed (`prompts/answer_v1.txt`) to cite only those IDs.
- The response parses `[N]` and `[N, M]` markers from the answer text:
  - `cited_ids` — IDs that exist in `sources` (good citations)
  - `invalid_citations` — IDs the LLM made up (e.g. `[7]` when only 5 sources). These are surfaced rather than dropped — they're a hallucination signal worth tracking.

### Redis caches
Two independent caches:

| Cache | Key | Hit condition | Saves |
|---|---|---|---|
| EmbeddingCache | `sha256(query)` | byte-identical question | ~50 ms (the `encode()` call) |
| SemanticCache | query embedding | cosine ≥ 0.92 **and** same `(mode, strategy, rerank)` tuple | full retrieve + LLM call |

Both degrade to a `NullCache` if Redis is down — the server keeps working, just without caching. Inspect hit rate via `GET /stats`.

<!-- TODO: paste cache-hit-rate chart here once you've collected enough queries -->

### Prompt versioning
The active prompt template lives at `prompts/answer_v1.txt`. On import, `app/prompts.py` hashes the file (SHA-256, first 12 chars) and exposes `PROMPT_VERSION = "answer_v1@<hash>"`. Every `/query` response and every `eval.py` report header includes this string — if you change the prompt and re-run benchmarks, you'll know immediately whether numbers came from the same prompt or different ones.

To roll a new version: save the new template as `prompts/answer_v2.txt`, change `ACTIVE_VERSION` in `app/prompts.py`. Old versions stay on disk for diffing in git.

### Architecture diagram

<!-- TODO: replace this ASCII version with a draw.io export once shipped publicly -->

```
              ┌─────────────────────────┐
              │   Client (curl / UI)    │
              └────────┬────────────────┘
                       │ HTTPS / SSE
                       ▼
              ┌─────────────────────────┐    ┌────────────────────┐
              │  FastAPI (uvicorn)      │◀──▶│  Redis             │
              │  /query, /query/stream  │    │  - embedding cache │
              │  /stats, /health        │    │  - semantic cache  │
              └────────┬────────────────┘    └────────────────────┘
                       │ retrieve()
                       ▼
              ┌─────────────────────────┐
              │  app.pipeline           │
              │  - vector / bm25 / rrf  │
              │  - cross-encoder rerank │
              └────────┬────────────────┘
              SQL │              │ HTTPS
                  ▼              ▼
        ┌──────────────────┐  ┌──────────────────┐
        │ pgvector (PG16)  │  │ Groq API         │
        │ chunks + ivfflat │  │ llama-3.3-70b    │
        └──────────────────┘  └──────────────────┘
```

## ColBERT v2 (SP7)

ColBERT replaces "embed-and-cosine" with **late interaction** — instead of pooling each document into a single vector, ColBERT keeps the per-token embeddings and, at query time, scores each query token against every document token (MaxSim) and sums. This means a query and a doc that share *some* important token can score high even when their pooled vectors don't.

### MaxSim vs cosine-over-pooled (2-paragraph version)

Standard bi-encoder retrieval (what SP1 does) encodes each chunk into one ~384-float vector. Retrieval is `cosine(q_vec, doc_vec)`. Cheap (one dot product per chunk), but the pooling step destroys fine-grained token information — a chunk containing a critical 3-word phrase gets averaged with hundreds of irrelevant tokens around it.

ColBERT v2 keeps a small (~128-dim) vector *per token* in both query and document. Scoring is `MaxSim`: for each query token `q_i`, take the maximum cosine similarity against any document token; sum across query tokens. Effectively a query token can "find" the most relevant point in the document, no matter where it lives. The PLAID engine makes this tractable at scale via residual compression + centroid-based pruning. Cost: a ColBERT index is roughly **~100× larger** than a single-vector index of the same corpus (per the spec note; we measure our actual ratio in `colbert_server/README.md`).

### How it's wired here

```
Main app (Py 3.14)              ColBERT sidecar (Py 3.12)
─────────────────────           ─────────────────────────
POST /query                ────▶ POST :8001/search
mode=colbert       HTTP          ragatouille → PLAID index
                                 (.ragatouille/colbert/indexes/)
```

The sidecar exists because RAGatouille's `voyager` dep has no Python 3.14 wheels. Rather than downgrade the whole stack, we isolate ColBERT in its own venv and HTTP-call it from the main app. Full setup in [`colbert_server/README.md`](colbert_server/README.md).

### When would this be worth deploying in production?

When (a) recall on exact-phrase or rare-term queries matters more than index storage cost, and (b) you can amortize the 100× storage hit because your corpus is small or your hardware is cheap. For a 100K-chunk corpus that's roughly the difference between 150MB and 15GB of index — still trivial. At 100M chunks (15TB) it stops being trivial. Most production RAG stays on bi-encoders + reranker (our SP4 setup) because that gets ~80% of the quality at 1% of the storage; ColBERT shines when those last 20% matter and budget allows.

<!-- TODO: paste measured ColBERT index size (du -sh .ragatouille/) here after build -->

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
