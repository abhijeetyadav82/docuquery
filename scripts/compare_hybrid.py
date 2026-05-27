"""
SP3 — Hybrid search comparison.

Runs 10 questions through all 3 search modes (vector, keyword, hybrid)
using the fixed chunking strategy and prints a comparison table.

Usage:
    python scripts/compare_hybrid.py
"""
import os
import sys
import pathlib

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

import psycopg2
from pgvector.psycopg2 import register_vector
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
STRATEGY = "fixed"
CANDIDATE_POOL = 50
TOP_K = 5
RRF_K = 60

QUESTIONS = [
    ("Q01", "What is the attention mechanism and how does it work?"),
    ("Q02", "How does the Transformer model differ from RNN-based architectures?"),
    ("Q03", "What is LoRA and how does it reduce the number of trainable parameters?"),
    ("Q04", "How does FlashAttention reduce memory usage during training?"),
    ("Q05", "What is Dense Passage Retrieval and how are passages ranked?"),
    ("Q06", "How does RAG combine retrieval with language model generation?"),
    ("Q07", "What is multi-head attention and why is it useful?"),
    ("Q08", "What datasets were used to evaluate the RAG model?"),
    ("Q09", "What is the rank of the low-rank matrices used in LoRA?"),
    ("Q10", "How does FlashAttention achieve IO-awareness in GPU memory?"),
]


def get_db():
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    register_vector(conn)
    return conn


def build_bm25(cur, strategy):
    cur.execute(
        "SELECT id, document_name, chunk_text, page_num FROM chunks WHERE strategy = %s",
        (strategy,),
    )
    rows = cur.fetchall()
    if not rows:
        return None, []
    corpus = [{"id": r[0], "doc": r[1], "text": r[2], "page": r[3]} for r in rows]
    tokenized = [c["text"].lower().split() for c in corpus]
    return BM25Okapi(tokenized), corpus


def vec_retrieve(cur, q_emb, strategy, k):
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
    return [{"chunk_id": r[0], "doc": r[1], "text": r[2], "page": r[3], "score": round(r[4], 3)} for r in rows]


def kw_retrieve(q, bm25_index, corpus, k):
    tokens = q.lower().split()
    scores = bm25_index.get_scores(tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        {"chunk_id": corpus[i]["id"], "doc": corpus[i]["doc"], "text": corpus[i]["text"],
         "page": corpus[i]["page"], "score": round(float(scores[i]), 3)}
        for i in ranked
    ]


def rrf(ranked_lists, k=RRF_K):
    rrf_scores = {}
    chunk_by_id = {}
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


def main():
    print("Loading embedding model ...")
    model = SentenceTransformer(EMBED_MODEL)

    print("Connecting to database ...")
    conn = get_db()
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM chunks WHERE strategy = %s", (STRATEGY,))
    n = cur.fetchone()[0]
    if n == 0:
        print(f"ERROR: no chunks for strategy '{STRATEGY}'. Run: python scripts/ingest.py --strategy fixed")
        sys.exit(1)
    print(f"  {n} fixed chunks found")

    print("Building BM25 index ...")
    bm25_index, corpus = build_bm25(cur, STRATEGY)

    print("\n## Hybrid search comparison (strategy=fixed)\n")
    col = 32
    header = (
        f"| {'qid':<4} | {'question':<45} | "
        f"{'vector top-1':<{col}} | {'keyword top-1':<{col}} | {'hybrid top-1':<{col}} |"
    )
    sep = "|------|" + "-"*47 + "|" + ("-"*(col+2) + "|") * 3
    print(header)
    print(sep)

    for qid, question in QUESTIONS:
        q_emb = model.encode([question])[0].tolist()
        vec = vec_retrieve(cur, q_emb, STRATEGY, CANDIDATE_POOL)
        kw = kw_retrieve(question, bm25_index, corpus, CANDIDATE_POOL)
        hybrid = rrf([vec, kw])

        def fmt(results):
            if not results:
                return "—"
            r = results[0]
            return f"{r['doc']} p{r['page']} ({r['score']})"

        print(
            f"| {qid:<4} | {question[:45]:<45} | "
            f"{fmt(vec)[:col]:<{col}} | {fmt(kw)[:col]:<{col}} | {fmt(hybrid)[:col]:<{col}} |"
        )

    print("\n\n## Full top-5 per question\n")
    for qid, question in QUESTIONS:
        print(f"### {qid}: {question}\n")
        q_emb = model.encode([question])[0].tolist()
        vec_full = vec_retrieve(cur, q_emb, STRATEGY, CANDIDATE_POOL)
        kw_full = kw_retrieve(question, bm25_index, corpus, CANDIDATE_POOL)
        hybrid_full = rrf([vec_full, kw_full])

        for mode_name, results in [
            ("vector", vec_full[:TOP_K]),
            ("keyword", kw_full[:TOP_K]),
            ("hybrid", hybrid_full[:TOP_K]),
        ]:
            print(f"**{mode_name}**")
            for i, r in enumerate(results, 1):
                snippet = r["text"][:120].replace("\n", " ")
                print(f"  {i}. [{r['score']}] {r['doc']} p{r['page']} — {snippet}...")
            print()

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
