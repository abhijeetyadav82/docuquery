"""DocuQuery FastAPI app — SP6: streaming, citations, caches, prompt versioning."""
import json
import os
import pathlib
import re
from contextlib import asynccontextmanager

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.pipeline import (
    STRATEGIES, LLM_MODEL,
    load_resources, retrieve, build_prompt,
)
from app.prompts import PROMPT_VERSION
from app.cache import build_cache, NullCache

TOP_K = 5
CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

_resources: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _resources.update(load_resources(load_reranker=True))
    print("Connecting to Redis ...")
    _resources["cache"] = build_cache()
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
    citation_id: int
    document_name: str
    page_num: int
    chunk_text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    cited_ids: list[int]
    invalid_citations: list[int]
    mode: str
    strategy: str
    reranked: bool
    prompt_version: str
    cache_hit: bool
    cached_similarity: float | None = None


# ────────────────────────── helpers ──────────────────────────


def _validate(req: QueryRequest) -> None:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question cannot be empty")
    if req.mode not in ("vector", "keyword", "hybrid", "colbert"):
        raise HTTPException(status_code=400, detail="mode must be vector, keyword, hybrid, or colbert")
    if req.strategy not in STRATEGIES:
        raise HTTPException(status_code=400, detail=f"strategy must be one of {STRATEGIES}")


def _embed(question: str) -> np.ndarray:
    """Get question embedding, checking the embedding cache first."""
    cache = _resources["cache"]
    cached = cache.get_embedding(question)
    if cached is not None:
        return cached
    emb = _resources["embedder"].encode([question])[0]
    cache.set_embedding(question, emb)
    return emb


def _build_sources(chunks: list[dict]) -> list[dict]:
    return [
        {
            "citation_id": i,
            "document_name": c["document_name"],
            "page_num": c["page_num"],
            "chunk_text": (c["chunk_text"][:200] + "...") if len(c["chunk_text"]) > 200 else c["chunk_text"],
        }
        for i, c in enumerate(chunks, start=1)
    ]


def _parse_citations(answer: str, max_id: int) -> tuple[list[int], list[int]]:
    """Extract [N] / [N, M] from the answer. Return (valid_ids, invalid_ids).

    Invalid IDs (e.g., [7] when only 5 chunks were passed) are surfaced rather
    than dropped — invalid citations are a hallucination signal.
    """
    cited: set[int] = set()
    for group in CITATION_RE.findall(answer):
        for tok in group.split(","):
            tok = tok.strip()
            if tok.isdigit():
                cited.add(int(tok))
    valid = sorted(i for i in cited if 1 <= i <= max_id)
    invalid = sorted(i for i in cited if not (1 <= i <= max_id))
    return valid, invalid


def _retrieve_and_prompt(req: QueryRequest, query_emb: np.ndarray) -> tuple[list[dict], list[dict], str]:
    """Run retrieval and build prompt + serializable sources. Returns (chunks, sources, prompt)."""
    chunks = retrieve(req.question, req.top_k, req.mode, req.strategy, req.rerank, _resources)
    if not chunks:
        raise HTTPException(status_code=404, detail="No chunks found. Did you run ingest?")
    sources = _build_sources(chunks)
    prompt = build_prompt(req.question, chunks)
    return chunks, sources, prompt


# ────────────────────────── /query ──────────────────────────


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    _validate(req)
    cache = _resources["cache"]

    query_emb = _embed(req.question)
    hit = cache.lookup_response(query_emb, req.mode, req.strategy, req.rerank)
    if hit:
        cached_resp = dict(hit["response"])
        cached_resp["cache_hit"] = True
        cached_resp["cached_similarity"] = hit["similarity"]
        return cached_resp

    chunks, sources, prompt = _retrieve_and_prompt(req, query_emb)

    completion = _resources["groq"].chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    answer = completion.choices[0].message.content.strip()
    cited, invalid = _parse_citations(answer, max_id=len(sources))

    response = {
        "answer": answer,
        "sources": sources,
        "cited_ids": cited,
        "invalid_citations": invalid,
        "mode": req.mode,
        "strategy": req.strategy,
        "reranked": req.rerank,
        "prompt_version": PROMPT_VERSION,
        "cache_hit": False,
        "cached_similarity": None,
    }

    cache.store_response(req.question, query_emb, response, req.mode, req.strategy, req.rerank)
    return response


# ────────────────────────── /query/stream ──────────────────────────


@app.post("/query/stream")
def query_stream(req: QueryRequest):
    """Stream the answer via Server-Sent Events.

    Event types:
      - meta   : sources, prompt_version, cache_hit (sent once, before tokens)
      - token  : a chunk of the answer text
      - final  : cited_ids, invalid_citations (sent after all tokens)
      - error  : if anything fails mid-stream
    """
    _validate(req)
    cache = _resources["cache"]

    query_emb = _embed(req.question)
    hit = cache.lookup_response(query_emb, req.mode, req.strategy, req.rerank)

    def sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    def gen():
        if hit:
            r = hit["response"]
            yield sse("meta", {
                "sources": r["sources"],
                "mode": r["mode"], "strategy": r["strategy"], "reranked": r["reranked"],
                "prompt_version": r["prompt_version"],
                "cache_hit": True, "cached_similarity": hit["similarity"],
            })
            yield sse("token", {"token": r["answer"]})
            yield sse("final", {"cited_ids": r["cited_ids"], "invalid_citations": r["invalid_citations"]})
            return

        chunks, sources, prompt = _retrieve_and_prompt(req, query_emb)
        yield sse("meta", {
            "sources": sources,
            "mode": req.mode, "strategy": req.strategy, "reranked": req.rerank,
            "prompt_version": PROMPT_VERSION,
            "cache_hit": False, "cached_similarity": None,
        })

        full_answer_parts: list[str] = []
        try:
            stream = _resources["groq"].chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                stream=True,
            )
            for completion_chunk in stream:
                delta = completion_chunk.choices[0].delta.content
                if delta:
                    full_answer_parts.append(delta)
                    yield sse("token", {"token": delta})
        except Exception as e:
            yield sse("error", {"detail": str(e)})
            return
        finally:
            answer = "".join(full_answer_parts).strip()
            cited, invalid = _parse_citations(answer, max_id=len(sources))
            yield sse("final", {"cited_ids": cited, "invalid_citations": invalid})

            if answer:
                response = {
                    "answer": answer,
                    "sources": sources,
                    "cited_ids": cited,
                    "invalid_citations": invalid,
                    "mode": req.mode,
                    "strategy": req.strategy,
                    "reranked": req.rerank,
                    "prompt_version": PROMPT_VERSION,
                    "cache_hit": False,
                    "cached_similarity": None,
                }
                cache.store_response(req.question, query_emb, response, req.mode, req.strategy, req.rerank)

    return StreamingResponse(gen(), media_type="text/event-stream")


# ────────────────────────── /stats /health ──────────────────────────


@app.get("/stats")
def stats():
    """Cache hit rate + entry counts."""
    return {
        "cache": _resources["cache"].stats(),
        "prompt_version": PROMPT_VERSION,
        "llm_model": LLM_MODEL,
    }


@app.get("/health")
def health():
    return {"status": "ok"}
