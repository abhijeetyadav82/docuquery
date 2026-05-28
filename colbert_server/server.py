"""
SP7 — ColBERT sidecar server (Python 3.12, separate venv from main app).

The main FastAPI app (Python 3.14, app/main.py) calls POST /search here when
mode=colbert. We run a sidecar because RAGatouille's `voyager` dep doesn't
have Python 3.14 wheels yet — the only clean path is to isolate ColBERT in
its own interpreter.

Run:
    source venv-colbert/bin/activate
    python colbert_server/server.py

It binds 0.0.0.0:8001 by default; override with COLBERT_HOST / COLBERT_PORT.
"""
import os
import pathlib
import sys

from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

import psycopg2
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

INDEX_NAME = os.environ.get("COLBERT_INDEX_NAME", "docuquery_colbert")
INDEX_PATH = f".ragatouille/colbert/indexes/{INDEX_NAME}"
HOST = os.environ.get("COLBERT_HOST", "0.0.0.0")
PORT = int(os.environ.get("COLBERT_PORT", "8001"))

_state: dict = {}


def load_state():
    if not pathlib.Path(INDEX_PATH).exists():
        print(f"ERROR: index not found at {INDEX_PATH}")
        print("Run: python colbert_server/build_index.py")
        sys.exit(1)

    print(f"Loading ColBERT index from {INDEX_PATH} ...")
    from ragatouille import RAGPretrainedModel
    _state["rag"] = RAGPretrainedModel.from_index(INDEX_PATH)

    print("Connecting to database ...")
    _state["db"] = psycopg2.connect(os.environ["DATABASE_URL"])
    print("Ready.")


app = FastAPI(title="DocuQuery ColBERT sidecar", on_startup=[load_state])


class SearchRequest(BaseModel):
    question: str
    k: int = 25


class ChunkResult(BaseModel):
    chunk_id: int
    document_name: str
    chunk_text: str
    page_num: int
    score: float


@app.post("/search", response_model=list[ChunkResult])
def search(req: SearchRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question cannot be empty")
    rag = _state["rag"]
    results = rag.search(query=req.question, k=req.k)
    if not results:
        return []

    ids = [int(r["document_id"]) for r in results]
    cur = _state["db"].cursor()
    cur.execute(
        "SELECT id, document_name, chunk_text, page_num FROM chunks WHERE id = ANY(%s)",
        (ids,),
    )
    chunks_by_id = {r[0]: r for r in cur.fetchall()}
    cur.close()

    out = []
    for r in results:
        cid = int(r["document_id"])
        row = chunks_by_id.get(cid)
        if row is None:
            continue
        out.append(ChunkResult(
            chunk_id=row[0],
            document_name=row[1],
            chunk_text=row[2],
            page_num=row[3],
            score=float(r["score"]),
        ))
    return out


@app.get("/health")
def health():
    return {"status": "ok", "index": INDEX_NAME}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
