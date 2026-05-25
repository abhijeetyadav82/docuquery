"""
SP2 — Chunking strategy comparison.

Runs 10 questions through all 3 strategies, retrieves top-5 chunks each,
and prints a markdown comparison table.

Usage:
    python scripts/compare_chunking.py

Output columns per strategy:
  - chunk_count   : total chunks in DB for that strategy
  - avg_len       : average chunk character length
  - top1_doc      : document name of the top retrieved chunk
  - quality       : leave blank — fill in manually after reviewing results
"""
import os
import sys
import pathlib

from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
STRATEGIES = ["fixed", "recursive", "semantic"]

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


def get_strategy_stats(cur, strategy: str) -> dict:
    cur.execute(
        "SELECT COUNT(*), AVG(LENGTH(chunk_text)) FROM chunks WHERE strategy = %s",
        (strategy,),
    )
    row = cur.fetchone()
    return {"chunk_count": row[0] or 0, "avg_len": round(row[1] or 0)}


def retrieve_top(cur, q_emb: list[float], strategy: str, k: int = 5) -> list[dict]:
    cur.execute(
        """
        SELECT document_name, chunk_text, page_num,
               1 - (embedding <=> %s::vector) AS score
        FROM chunks
        WHERE strategy = %s
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (q_emb, strategy, q_emb, k),
    )
    rows = cur.fetchall()
    return [{"doc": r[0], "text": r[1], "page": r[2], "score": round(r[3], 3)} for r in rows]


def main():
    print("Loading embedding model ...")
    model = SentenceTransformer(EMBED_MODEL)

    print("Connecting to database ...")
    conn = get_db()
    cur = conn.cursor()

    # Check all strategies have data
    for s in STRATEGIES:
        cur.execute("SELECT COUNT(*) FROM chunks WHERE strategy = %s", (s,))
        n = cur.fetchone()[0]
        if n == 0:
            print(f"ERROR: no chunks for strategy '{s}'. Run: python scripts/ingest.py --strategy {s}")
            sys.exit(1)

    # Gather per-strategy stats
    stats = {s: get_strategy_stats(cur, s) for s in STRATEGIES}

    print("\n## Corpus stats\n")
    header = "| strategy | chunk_count | avg_len_chars |"
    sep    = "|----------|-------------|---------------|"
    print(header)
    print(sep)
    for s in STRATEGIES:
        print(f"| {s:<8} | {stats[s]['chunk_count']:>11} | {stats[s]['avg_len']:>13} |")

    print("\n\n## Retrieval results — top-1 source per question\n")
    col_w = 30
    header2 = f"| {'qid':<4} | {'question':<45} | " + " | ".join(
        f"{'top1 ('+s+')':<col_w}".format(col_w=col_w) for s in STRATEGIES
    ) + " |"
    sep2 = "|" + "|".join(["-"*6, "-"*47] + ["-"*(col_w+2)]*3) + "|"
    print(header2)
    print(sep2)

    for qid, question in QUESTIONS:
        q_emb = model.encode([question])[0].tolist()
        row_parts = [f"| {qid:<4} | {question[:44]:<44} |"]
        for strategy in STRATEGIES:
            results = retrieve_top(cur, q_emb, strategy, k=5)
            if results:
                top = results[0]
                cell = f"{top['doc']} p{top['page']} ({top['score']})"
            else:
                cell = "—"
            row_parts.append(f" {cell[:col_w-1]:<{col_w-1}} |")
        print("".join(row_parts))

    print("\n\n## Full top-5 results per question\n")
    for qid, question in QUESTIONS:
        print(f"### {qid}: {question}\n")
        q_emb = model.encode([question])[0].tolist()
        for strategy in STRATEGIES:
            results = retrieve_top(cur, q_emb, strategy, k=5)
            print(f"**{strategy}**")
            for i, r in enumerate(results, 1):
                snippet = r["text"][:120].replace("\n", " ")
                print(f"  {i}. [{r['score']}] {r['doc']} p{r['page']} — {snippet}...")
            print()

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
