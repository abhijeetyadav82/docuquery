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
| `mode` | string | `hybrid` | `vector`, `keyword`, `hybrid`, or `colbert` (SP7 — needs the sidecar running) |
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
│   ├── qa_set.yaml         # SP5: labeled QA set — 50 questions with gold chunk ids
│   ├── qa_set_colbert.yaml # SP7: the 20-question subset covering the 2 ColBERT-indexed papers
│   └── configs/            # SP5: baseline / hybrid / hybrid_rerank; SP7: *_2p.yaml + colbert.yaml
├── colbert_ext/             # SP7: ColBERT sidecar (own venv — see colbert_ext/requirements.txt)
│   ├── compat.py           # py3.14 import stubs for RAGatouille's unused training deps
│   ├── build_index.py      # pgvector chunks → PLAID index (chunk id = document_id)
│   ├── service.py          # Flask sidecar: POST /search → [{chunk_id, score}]
│   └── run_service.sh      # start the sidecar on :8010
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
| 5 | Evaluation pipeline (RAGAS + calibrated judge) | ✅ Done — judge calibrated to 90% agreement; faithfulness 0.953 ± 0.002 (50 Q × 3 runs) |
| 6 | Production polish (streaming, citations, Redis cache, prompt versioning) | ✅ Done |
| 7 | ColBERT v2 via RAGatouille | ✅ Done (isolated venv + sidecar; see below) |

## Production polish (SP6)

### Streaming
The new `/query/stream` endpoint streams tokens via SSE as Groq generates them. The `final` event delivers `cited_ids` and `invalid_citations` after generation completes.

Try it: `curl -N -X POST localhost:8000/query/stream -H "Content-Type: application/json" -d '{"question": "What is LoRA?"}'`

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

### Prompt versioning
The active prompt template lives at `prompts/answer_v1.txt`. On import, `app/prompts.py` hashes the file (SHA-256, first 12 chars) and exposes `PROMPT_VERSION = "answer_v1@<hash>"`. Every `/query` response and every `eval.py` report header includes this string — if you change the prompt and re-run benchmarks, you'll know immediately whether numbers came from the same prompt or different ones.

To roll a new version: save the new template as `prompts/answer_v2.txt`, change `ACTIVE_VERSION` in `app/prompts.py`. Old versions stay on disk for diffing in git.

### Architecture diagram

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

## ColBERT v2 late interaction (SP7)

`mode=colbert` retrieves with [ColBERT v2](https://arxiv.org/abs/2112.01488) (PLAID engine, via RAGatouille) over a bounded slice of the corpus — 2 of the 5 papers (*Attention Is All You Need* + *DPR*), 129 fixed-strategy chunks. Bounded on purpose: token-level indexes are the storage-expensive end of retrieval, and the point of SP7 is a measured comparison, not a full migration.

### MaxSim vs pooled-vector cosine

A bi-encoder like MiniLM runs the whole chunk through the encoder and then *pools* all token embeddings into one 384-dim vector — averaging away which individual words carried the meaning. Retrieval is then a single cosine comparison between two pooled summaries. That's cheap (one vector per chunk) but lossy: a query like "why scale by 1/√dk" has to hope the *summary* of the right chunk lands near the *summary* of the question, even though only a couple of sentences in the chunk are actually about scaling.

ColBERT skips the pooling. Every token in the document keeps its own contextualized 128-dim vector (precomputed at index time), and every token in the query gets one at search time. The score is **MaxSim**: each query token independently finds the single document token it matches best, and those per-token maxima are summed — `score(q,d) = Σᵢ maxⱼ (qᵢ·dⱼ)`. The interaction between query and document happens *late* (after encoding, at the token level), so it keeps the bi-encoder's precomputability while recovering the term-level matching a cross-encoder gets by re-reading the pair together. The price is storing L_d vectors per chunk instead of one.

### Measured storage tradeoff (same 129 chunks)

| Representation | On disk | Ratio |
|---|---|---|
| Single-vector (all-MiniLM-L6-v2, 384-dim fp32) | 0.20 MB | 1× |
| ColBERT v2 PLAID index (22,338 token vectors, residual-compressed) | 2.24 MB | **11.3×** |
| (uncompressed token vectors would be 128-dim fp32 × 22,338 ≈ 11.4 MB) | — | ~57× |

ColBERT v2's residual compression is what makes this workable at all — it cut the naive ~57× token-level cost down to 11.3× here. On a small corpus that's megabytes and irrelevant; at 1M documents it's the difference between ~0.5 GB and ~50+ GB of index.

**Would I deploy this in production?** On these measurements ColBERT matched the hybrid+rerank pipeline's quality in a single stage — but it never beat plain hybrid on recall@5, and it costs ~11× the index storage plus a second model-serving stack, so for this corpus I'd ship hybrid(+rerank) and reach for ColBERT only when a corpus is small-but-high-value and the reranker's per-query latency (not storage) is the binding constraint.

### Running it

ColBERT lives in its own venv (`venv-colbert`) because colbert-ai needs transformers 4.x while the main stack is on 5.x — and runs as a small HTTP sidecar the pipeline calls:

```bash
# one-time setup
python3.14 -m venv venv-colbert
./venv-colbert/bin/pip install -r colbert_ext/requirements.txt
./venv-colbert/bin/pip install --no-deps "ragatouille==0.0.9.post2"

# build the PLAID index (2 papers, ~2 min on CPU)
PATH="$PWD/venv-colbert/bin:$PATH" ./venv-colbert/bin/python colbert_ext/build_index.py

# start the sidecar (port 8010), then query with mode=colbert
./colbert_ext/run_service.sh &
curl -s -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "How is scaled dot-product attention computed?", "mode": "colbert", "rerank": false}'
```

`colbert_ext/compat.py` stubs two RAGatouille dependencies that can't exist on Python 3.14 (`voyager`, legacy `langchain` 0.x) — both are only touched on training paths this project never uses; the retrieval path (colbert-ai + faiss) is fully real.

### Eval: ColBERT vs the other configs

The comparison runs on the 20 labeled questions covering the 2 indexed papers (`eval_data/qa_set_colbert.yaml`), with the non-ColBERT configs restricted to the same 2 papers (`papers:` filter) so recall is apples-to-apples:

```bash
./colbert_ext/run_service.sh &   # sidecar must be up
python eval.py --compare eval_data/configs/baseline_2p.yaml eval_data/configs/hybrid_2p.yaml \
  eval_data/configs/hybrid_rerank_2p.yaml eval_data/configs/colbert.yaml \
  --qa-set eval_data/qa_set_colbert.yaml
```

Retrieval metrics on the 20-question subset (deterministic, free):

| metric | baseline_2p | hybrid_2p | hybrid_rerank_2p | colbert |
|---|---|---|---|---|
| recall@1 | 0.250 | 0.225 | 0.250 | 0.250 |
| recall@3 | 0.450 | 0.475 | 0.425 | **0.475** |
| recall@5 | 0.500 | **0.650** | 0.550 | 0.550 |
| mrr | 0.443 | 0.455 | **0.489** | 0.487 |

Generation metrics on the 10 attention-paper questions (RAGAS, **mean ± std over 3 runs**; generation + judge on local `qwen3-4b:latest` — the same judge family the SP5 calibration validated at 90% agreement):

| metric | baseline_2p | hybrid_2p | hybrid_rerank_2p | colbert |
|---|---|---|---|---|
| recall@5 (this subset) | 0.650 | **0.850** | 0.650 | 0.750 |
| faithfulness | 0.793 ± 0.000 | **0.875 ± 0.000** | 0.850 ± 0.000 | 0.800 ± 0.000 |
| answer_relevancy | 0.834 ± 0.001 | **0.842 ± 0.000** | 0.743 ± 0.002 | 0.753 ± 0.003 |

(A single-run pass with a Groq `llama-3.1-8b-instant` judge produced visibly different absolute scores *and* a different faithfulness ranking — e.g. it scored baseline 0.917 where the local judge says 0.793. Same pipeline, same answers, different judge. That judge-sensitivity is exactly why SP5's calibration step exists, and why the calibrated-judge table above is the one to trust.)

What the numbers say:

- **ColBERT as a *single-stage* retriever matches or beats the two-stage hybrid+cross-encoder pipeline here** (recall@5 0.550 vs 0.550, MRR 0.487 vs 0.489 on 20 questions; 0.750 vs 0.650 recall@5 on the attention subset) — the "approaches cross-encoder quality without a second stage" claim from the ColBERT paper, reproduced on a tiny corpus.
- **Plain hybrid (BM25 + vector + RRF) still wins recall@5** — token-level semantic matching doesn't replace exact keyword matching; they're complementary signals.
- **Under the calibrated judge, faithfulness loosely tracks retrieval quality** (hybrid 0.875 at recall@5 0.850, baseline 0.793 at 0.650) — better chunks give the model less reason to drift off-context. But remember the SP5 lesson: faithfulness measures groundedness in whatever was retrieved, not factual correctness.
- Caveats, honestly: 10 questions per cell is a small sample, and the judge calibration (90% agreement) was measured for faithfulness on this paper's questions — answer_relevancy is unshadowed. The ±0.00x stds say the judge is repeatable, not that it's right.

Two operational gotchas discovered on the way (both fixed in `evals/ragas_runner.py`): ragas 0.4.x hard-imports a module deleted from langchain-community 1.x (stubbed), and RAGAS `answer_relevancy` requests `n=3` completions per call, which Groq's API rejects outright — `strictness` is dropped to 1 for Groq judges, or every row silently NaNs.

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
4. **Calibrate** (critique-shadowing, per Hamel Husain): `python eval.py --calibrate --config <cfg> --limit 10` dumps each question's answer + judge faithfulness score with a blank `human_pass`; fill the labels, then `python eval.py --agreement <labels.yaml>` reports judge↔human agreement.

### Results

| What | Number |
|---|---|
| Judge↔human agreement (faithfulness, threshold 0.5) | **90%** (9/10, one too-lenient case) |
| Faithfulness, 50 Q × 3 runs (calibrated local judge) | **0.953 ± 0.002** |
| Answer relevancy, same run | 0.845 ± 0.003 |

Full calibration write-up — including the finding that a factually-wrong answer scored faithfulness 1.0 because *faithfulness measures groundedness, not correctness* — in [`eval_reports/calibration_faithfulness.md`](eval_reports/calibration_faithfulness.md).

### Judge LLM

Configurable in each config YAML:

| `judge_provider` | LLM used | Cost | Notes |
|---|---|---|---|
| `groq` (default) | `llama-3.3-70b-versatile` | Free | Reuses `GROQ_API_KEY` from `.env`; free tier caps at 100k tokens/day — too small for a full RAGAS run |
| `openai` | `gpt-4o-mini` | Paid | Set `OPENAI_API_KEY`; spec's recommended judge |
| `local` | any OpenAI-compatible server (e.g. Ollama) | Free | Set `LLM_BASE_URL` (+ `--judge-provider local --judge-model <id>`); what the committed results used |

## License

[MIT](LICENSE)
