"""
SP7 — Build a ColBERT v2 index over a slice of the chunks table.

Per the spec, ColBERT's storage cost is ~100× a single-vector index, so we
index a BOUNDED slice (default: 2 of the 5 papers). The chunks come from the
same `chunks` table we already use for vector/BM25, so retrieval results can
be compared directly via chunk_id in the eval CLI.

Run this in the venv-colbert (Python 3.12) environment:

    source venv-colbert/bin/activate
    python colbert_server/build_index.py --papers attention_is_all_you_need lora

After it finishes:
    du -sh .ragatouille/      # measure the index size; paste into README
"""
import argparse
import os
import pathlib
import subprocess
import sys

from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

import psycopg2

DEFAULT_PAPERS = ["attention_is_all_you_need", "lora"]
DEFAULT_STRATEGY = "fixed"
INDEX_NAME = "docuquery_colbert"


def fetch_chunks(papers: list[str], strategy: str) -> list[dict]:
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, document_name, chunk_text, page_num
        FROM chunks
        WHERE strategy = %s AND document_name = ANY(%s)
        ORDER BY id
        """,
        (strategy, papers),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return [{"id": r[0], "doc": r[1], "text": r[2], "page": r[3]} for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--papers", nargs="+", default=DEFAULT_PAPERS,
                        help=f"Document names to index (default: {DEFAULT_PAPERS})")
    parser.add_argument("--strategy", default=DEFAULT_STRATEGY,
                        help="Chunking strategy to source from (default: fixed)")
    parser.add_argument("--index-name", default=INDEX_NAME)
    args = parser.parse_args()

    chunks = fetch_chunks(args.papers, args.strategy)
    if not chunks:
        print(f"ERROR: no chunks found for strategy={args.strategy} papers={args.papers}")
        sys.exit(1)
    print(f"Fetched {len(chunks)} chunks across {len(args.papers)} papers")

    print("Loading ColBERTv2 model (~470MB on first run) ...")
    from ragatouille import RAGPretrainedModel
    rag = RAGPretrainedModel.from_pretrained("colbert-ir/colbertv2.0")

    print(f"Indexing as '{args.index_name}' ...")
    rag.index(
        collection=[c["text"] for c in chunks],
        document_ids=[str(c["id"]) for c in chunks],
        document_metadatas=[{"doc": c["doc"], "page": c["page"]} for c in chunks],
        index_name=args.index_name,
        max_document_length=512,
        split_documents=False,   # chunks are already pre-sized
    )

    print("\nIndex built. Measure size:")
    index_root = pathlib.Path(".ragatouille")
    if index_root.exists():
        try:
            out = subprocess.check_output(["du", "-sh", str(index_root)], text=True).strip()
            print(f"  {out}")
        except Exception as e:
            print(f"  (du failed: {e})")
    print("\nStart the server with:  python colbert_server/server.py")


if __name__ == "__main__":
    main()
