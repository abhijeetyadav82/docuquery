"""SP7 — build the ColBERT (PLAID) index over a bounded slice of the corpus.

Run with the *colbert* venv:
    ./venv-colbert/bin/python colbert_ext/build_index.py

Pulls fixed-strategy chunks for COLBERT_PAPERS from Postgres and indexes them
with RAGatouille, using the pgvector row id as the ColBERT document_id so
retrieval results map 1:1 onto the ids the eval's gold labels use.

Prints the storage comparison (ColBERT index dir vs the single-vector
equivalent for the same chunks) for the README.
"""
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import colbert_ext.compat  # noqa: F401  (must precede ragatouille)

import psycopg2
from dotenv import load_dotenv
from ragatouille import RAGPretrainedModel

load_dotenv(ROOT / ".env")

COLBERT_PAPERS = ["attention_is_all_you_need", "dpr_dense_passage_retrieval"]
INDEX_NAME = "docuquery_sp7"
INDEX_ROOT = ROOT / ".ragatouille"  # RAGatouille's default layout, kept in-repo (gitignored)


def main() -> None:
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, chunk_text, pg_column_size(embedding)
        FROM chunks
        WHERE strategy = 'fixed' AND document_name = ANY(%s)
        ORDER BY id
        """,
        (COLBERT_PAPERS,),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    if not rows:
        sys.exit("No chunks found — run scripts/ingest.py first.")

    ids = [str(r[0]) for r in rows]
    texts = [r[1] for r in rows]
    pg_vector_bytes = sum(r[2] for r in rows)
    print(f"Indexing {len(rows)} fixed-strategy chunks from {COLBERT_PAPERS}")

    model = RAGPretrainedModel.from_pretrained("colbert-ir/colbertv2.0")
    path = model.index(
        collection=texts,
        document_ids=ids,
        index_name=INDEX_NAME,
        split_documents=False,
        use_faiss=True,
    )
    print(f"\nIndex written to: {path}")

    du = subprocess.run(["du", "-sb", path], capture_output=True, text=True)
    colbert_bytes = int(du.stdout.split()[0])
    minilm_bytes = len(rows) * 384 * 4  # raw fp32 all-MiniLM-L6-v2 vectors
    print("\n── Storage comparison (same chunks) ──")
    print(f"single-vector, raw fp32 384-dim      : {minilm_bytes / 1e6:.2f} MB")
    print(f"single-vector, as stored in pgvector : {pg_vector_bytes / 1e6:.2f} MB")
    print(f"ColBERT PLAID index on disk          : {colbert_bytes / 1e6:.2f} MB")
    print(f"ratio (PLAID / raw single-vector)    : {colbert_bytes / minilm_bytes:.1f}x")


if __name__ == "__main__":
    main()
