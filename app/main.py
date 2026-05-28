"""DocuQuery FastAPI app — wraps app.pipeline behind POST /query and GET /health."""
import os
import pathlib
from contextlib import asynccontextmanager

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.pipeline import STRATEGIES, load_resources, retrieve, generate

TOP_K = 5

_resources: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _resources.update(load_resources(load_reranker=True))
    print("Ready.")
    yield
    _resources["db"].close()


app = FastAPI(title="DocuQuery", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str
    top_k: int = TOP_K
    mode: str = "hybrid"
    strategy: str = "fixed"
    rerank: bool = True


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


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question cannot be empty")
    if req.mode not in ("vector", "keyword", "hybrid"):
        raise HTTPException(status_code=400, detail="mode must be vector, keyword, or hybrid")
    if req.strategy not in STRATEGIES:
        raise HTTPException(status_code=400, detail=f"strategy must be one of {STRATEGIES}")

    chunks = retrieve(req.question, req.top_k, req.mode, req.strategy, req.rerank, _resources)
    if not chunks:
        raise HTTPException(status_code=404, detail="No chunks found. Did you run ingest?")

    answer = generate(req.question, chunks, _resources)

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
