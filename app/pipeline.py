"""Retrieval + generation pipeline — importable from both the FastAPI app and the eval CLI.

The FastAPI lifespan and the eval CLI both call `load_resources()` once at startup,
then pass the resulting dict into `retrieve()` and `generate()`.
"""
import os

import httpx
import psycopg2
from pgvector.psycopg2 import register_vector
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from groq import Groq

from app.prompts import PROMPT_TEXT, PROMPT_VERSION

COLBERT_URL = os.environ.get("COLBERT_URL", "http://localhost:8001")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "BAAI/bge-reranker-base"
LLM_MODEL = "llama-3.3-70b-versatile"
STRATEGIES = ["fixed", "recursive", "semantic"]
CANDIDATE_POOL = 50
RERANK_CANDIDATES = 25
RRF_K = 60


def load_resources(load_reranker: bool = True) -> dict:
    """Load embedder, optional reranker, DB, Groq client, and BM25 indices."""
    print("Loading embedding model ...")
    embedder = SentenceTransformer(EMBED_MODEL)

    reranker = None
    if load_reranker:
        print(f"Loading reranker model ({RERANK_MODEL}, ~280MB on first run) ...")
        reranker = CrossEncoder(RERANK_MODEL)

    print("Connecting to database ...")
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    register_vector(conn)

    groq = Groq(api_key=os.environ["GROQ_API_KEY"])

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

    return {
        "embedder": embedder,
        "reranker": reranker,
        "db": conn,
        "groq": groq,
        "bm25": bm25,
    }


def retrieve_vector(question: str, k: int, strategy: str, resources: dict) -> list[dict]:
    embedder: SentenceTransformer = resources["embedder"]
    conn = resources["db"]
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


def retrieve_keyword(question: str, k: int, strategy: str, resources: dict) -> list[dict]:
    bm25_data = resources["bm25"].get(strategy)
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


def retrieve_colbert(question: str, k: int) -> list[dict]:
    """Late-interaction retrieval via the colbert_server sidecar (Python 3.12 venv).

    The main app (3.14) can't host RAGatouille — voyager has no 3.14 wheels —
    so we delegate to a sidecar HTTP service. See colbert_server/README.md.
    Raises a clear error if the sidecar is unreachable.
    """
    try:
        resp = httpx.post(f"{COLBERT_URL}/search", json={"question": question, "k": k}, timeout=30.0)
        resp.raise_for_status()
    except httpx.RequestError as e:
        raise RuntimeError(
            f"ColBERT sidecar unreachable at {COLBERT_URL}. "
            f"Start it via `python colbert_server/server.py` in the 3.12 venv. ({e})"
        )
    return resp.json()


def rerank_chunks(question: str, chunks: list[dict], top_k: int, resources: dict) -> list[dict]:
    reranker: CrossEncoder = resources["reranker"]
    if reranker is None:
        raise RuntimeError("Reranker not loaded. Pass load_reranker=True to load_resources().")
    pairs = [(question, c["chunk_text"]) for c in chunks]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:top_k]]


def retrieve(
    question: str,
    top_k: int,
    mode: str,
    strategy: str,
    rerank: bool,
    resources: dict,
) -> list[dict]:
    """Top-level retrieval: dispatches to vector/keyword/hybrid + optional rerank."""
    candidate_k = RERANK_CANDIDATES if rerank else top_k

    if mode == "vector":
        chunks = retrieve_vector(question, candidate_k, strategy, resources)
    elif mode == "keyword":
        chunks = retrieve_keyword(question, candidate_k, strategy, resources)
    elif mode == "hybrid":
        vec = retrieve_vector(question, CANDIDATE_POOL, strategy, resources)
        kw = retrieve_keyword(question, CANDIDATE_POOL, strategy, resources)
        chunks = rrf([vec, kw])[:candidate_k]
    elif mode == "colbert":
        chunks = retrieve_colbert(question, candidate_k)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use: vector, keyword, hybrid, colbert")

    if rerank:
        return rerank_chunks(question, chunks, top_k, resources)
    return chunks[:top_k]


def build_prompt(question: str, chunks: list[dict]) -> str:
    context_parts = []
    for i, c in enumerate(chunks, start=1):
        context_parts.append(
            f"[{i}] (Source: {c['document_name']}, page {c['page_num']})\n{c['chunk_text']}"
        )
    context = "\n\n---\n\n".join(context_parts)
    return PROMPT_TEXT.format(context=context, question=question)


def generate(question: str, chunks: list[dict], resources: dict, temperature: float = 0.1) -> str:
    """Run the LLM on (question, retrieved chunks). Returns the answer string."""
    prompt = build_prompt(question, chunks)
    groq_client: Groq = resources["groq"]
    completion = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return completion.choices[0].message.content.strip()
