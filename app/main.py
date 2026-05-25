"""DocuQuery FastAPI app — Sub-Project 1 baseline."""
import os
import pathlib
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer
from groq import Groq
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.3-70b-versatile"
TOP_K = 5

_resources: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading embedding model ...")
    _resources["embedder"] = SentenceTransformer(EMBED_MODEL)
    print("Connecting to database ...")
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    register_vector(conn)
    _resources["db"] = conn
    _resources["groq"] = Groq(api_key=os.environ["GROQ_API_KEY"])
    print("Ready.")
    yield
    conn.close()


app = FastAPI(title="DocuQuery", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str
    top_k: int = TOP_K


class Source(BaseModel):
    document_name: str
    page_num: int
    chunk_text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]


def retrieve(question: str, top_k: int) -> list[dict]:
    embedder: SentenceTransformer = _resources["embedder"]
    conn = _resources["db"]

    q_emb = embedder.encode([question])[0].tolist()

    cur = conn.cursor()
    cur.execute(
        """
        SELECT document_name, chunk_text, page_num,
               1 - (embedding <=> %s::vector) AS score
        FROM chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (q_emb, q_emb, top_k),
    )
    rows = cur.fetchall()
    cur.close()
    return [
        {"document_name": r[0], "chunk_text": r[1], "page_num": r[2], "score": r[3]}
        for r in rows
    ]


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

    chunks = retrieve(req.question, req.top_k)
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

    return QueryResponse(answer=answer, sources=sources)


@app.get("/health")
def health():
    return {"status": "ok"}
