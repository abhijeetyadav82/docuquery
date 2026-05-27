"""DocuQuery FastAPI app — SP4: hybrid search + cross-encoder reranking."""
import os
import pathlib
from contextlib import asynccontextmanager

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

import psycopg2
from pgvector.psycopg2 import register_vector
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from groq import Groq
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "BAAI/bge-reranker-base"
LLM_MODEL = "llama-3.3-70b-versatile"
TOP_K = 5
CANDIDATE_POOL = 50    # candidates per method fetched before RRF
RERANK_CANDIDATES = 25 # pool handed to cross-encoder (post-RRF, pre-rerank)
STRATEGIES = ["fixed", "recursive", "semantic"]
RRF_K = 60

_resources: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading embedding model ...")
    _resources["embedder"] = SentenceTransformer(EMBED_MODEL)

    print("Loading reranker model (BAAI/bge-reranker-base, ~280MB on first run) ...")
    _resources["reranker"] = CrossEncoder(RERANK_MODEL)

    print("Connecting to database ...")
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    register_vector(conn)
    _resources["db"] = conn
    _resources["groq"] = Groq(api_key=os.environ["GROQ_API_KEY"])

    print("Building BM25 indices ...")
    cur = conn.cursor()
    bm25: dict = {}
    for strategy in STRATEGIES:
        cur.execute(
            "SELECT id, document_name, chunk_text, page_num FROM chunks WHERE strategy = %s",
            (strategy,),
        )
        rows = cur.fetchall()
        if rows:
            corpus = [{"id": r[0], "doc": r[1], "text": r[2], "page": r[3]} for r in rows]
            tokenized = [c["text"].lower().split() for c in corpus]
            bm25[strategy] = {"index": BM25Okapi(tokenized), "corpus": corpus}
            print(f"  {strategy}: {len(corpus)} chunks indexed")
        else:
            print(f"  {strategy}: no chunks (run ingest first)")
    cur.close()
    _resources["bm25"] = bm25

    print("Ready.")
    yield
    conn.close()


app = FastAPI(title="DocuQuery", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str
    top_k: int = TOP_K
    mode: str = "hybrid"    # vector | keyword | hybrid
    strategy: str = "fixed"
    rerank: bool = True     # cross-encoder reranking on by default


class Source(BaseModel):
    document_name: str
    page_num: int
    chunk_text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    mode: str
    strategy: str
    reranked: bool


def retrieve_vector(question: str, k: int, strategy: str) -> list[dict]:
    embedder: SentenceTransformer = _resources["embedder"]
    conn = _resources["db"]
    q_emb = embedder.encode([question])[0].tolist()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, document_name, chunk_text, page_num,
               1 - (embedding <=> %s::vector) AS score
        FROM chunks
        WHERE strategy = %s
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (q_emb, strategy, q_emb, k),
    )
    rows = cur.fetchall()
    cur.close()
    return [
        {"chunk_id": r[0], "document_name": r[1], "chunk_text": r[2], "page_num": r[3], "score": r[4]}
        for r in rows
    ]


def retrieve_keyword(question: str, k: int, strategy: str) -> list[dict]:
    bm25_data = _resources["bm25"].get(strategy)
    if not bm25_data:
        return []
    tokens = question.lower().split()
    scores = bm25_data["index"].get_scores(tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    corpus = bm25_data["corpus"]
    return [
        {
            "chunk_id": corpus[i]["id"],
            "document_name": corpus[i]["doc"],
            "chunk_text": corpus[i]["text"],
            "page_num": corpus[i]["page"],
            "score": float(scores[i]),
        }
        for i in ranked
    ]


def rrf(ranked_lists: list[list[dict]], k: int = RRF_K) -> list[dict]:
    """Reciprocal Rank Fusion: score(d) = Σ 1/(k + rank_i(d))"""
    rrf_scores: dict[int, float] = {}
    chunk_by_id: dict[int, dict] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked):
            cid = chunk["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
            chunk_by_id[cid] = chunk
    sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)
    result = []
    for cid in sorted_ids:
        c = dict(chunk_by_id[cid])
        c["score"] = round(rrf_scores[cid], 6)
        result.append(c)
    return result


def rerank_chunks(question: str, chunks: list[dict], top_k: int) -> list[dict]:
    reranker: CrossEncoder = _resources["reranker"]
    pairs = [(question, c["chunk_text"]) for c in chunks]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:top_k]]


def retrieve(question: str, top_k: int, mode: str, strategy: str, rerank: bool) -> list[dict]:
    # When reranking, fetch a larger candidate pool first
    candidate_k = RERANK_CANDIDATES if rerank else top_k

    if mode == "vector":
        chunks = retrieve_vector(question, candidate_k, strategy)
    elif mode == "keyword":
        chunks = retrieve_keyword(question, candidate_k, strategy)
    elif mode == "hybrid":
        vec = retrieve_vector(question, CANDIDATE_POOL, strategy)
        kw = retrieve_keyword(question, CANDIDATE_POOL, strategy)
        chunks = rrf([vec, kw])[:candidate_k]
    else:
        raise HTTPException(status_code=400, detail=f"Unknown mode '{mode}'. Use: vector, keyword, hybrid")

    if rerank:
        return rerank_chunks(question, chunks, top_k)
    return chunks[:top_k]


def build_prompt(question: str, chunks: list[dict]) -> str:
    context_parts = []
    for i, c in enumerate(chunks, start=1):
        context_parts.append(
            f"[{i}] (Source: {c['document_name']}, page {c['page_num']})\n{c['chunk_text']}"
        )
    context = "\n\n---\n\n".join(context_parts)
    return f"""You are a research assistant. Answer the question using ONLY the provided context.
Cite sources using [1], [2], etc. If the answer isn't in the context, say so.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question cannot be empty")
    if req.mode not in ("vector", "keyword", "hybrid"):
        raise HTTPException(status_code=400, detail="mode must be vector, keyword, or hybrid")
    if req.strategy not in STRATEGIES:
        raise HTTPException(status_code=400, detail=f"strategy must be one of {STRATEGIES}")

    chunks = retrieve(req.question, req.top_k, req.mode, req.strategy, req.rerank)
    if not chunks:
        raise HTTPException(status_code=404, detail="No chunks found. Did you run ingest?")

    prompt = build_prompt(req.question, chunks)

    groq_client: Groq = _resources["groq"]
    completion = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    answer = completion.choices[0].message.content.strip()

    sources = [
        Source(
            document_name=c["document_name"],
            page_num=c["page_num"],
            chunk_text=c["chunk_text"][:200] + "..." if len(c["chunk_text"]) > 200 else c["chunk_text"],
        )
        for c in chunks
    ]

    return QueryResponse(
        answer=answer,
        sources=sources,
        mode=req.mode,
        strategy=req.strategy,
        reranked=req.rerank,
    )


@app.get("/health")
def health():
    return {"status": "ok"}
