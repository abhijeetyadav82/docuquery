"""
Ingest PDFs into pgvector.

Usage:
    python scripts/ingest.py                  # ingest all PDFs in data/pdfs/
    python scripts/ingest.py path/to/file.pdf # ingest one file
"""
import os
import sys
import pathlib
import argparse

from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

import psycopg2
from pgvector.psycopg2 import register_vector
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_db():
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    register_vector(conn)
    return conn


def extract_pages(pdf_path: pathlib.Path) -> list[tuple[int, str]]:
    """Return list of (page_num, text) for each page."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.replace("\x00", "").strip()
        if text:
            pages.append((i, text))
    return pages


def chunk_text(text: str, page_num: int) -> list[dict]:
    """Fixed-size chunks with overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        if chunk.strip():
            chunks.append({"text": chunk, "page_num": page_num})
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def ingest_pdf(pdf_path: pathlib.Path, model: SentenceTransformer, conn) -> int:
    doc_name = pdf_path.stem
    pages = extract_pages(pdf_path)
    if not pages:
        print(f"  [warn] no text extracted from {pdf_path.name}")
        return 0

    all_chunks = []
    for page_num, page_text in pages:
        all_chunks.extend(chunk_text(page_text, page_num))

    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=False, batch_size=64)

    cur = conn.cursor()
    # Remove existing chunks for this document so re-ingestion is idempotent
    cur.execute("DELETE FROM chunks WHERE document_name = %s", (doc_name,))

    for chunk, emb in zip(all_chunks, embeddings):
        cur.execute(
            "INSERT INTO chunks (document_name, chunk_text, embedding, page_num) VALUES (%s, %s, %s, %s)",
            (doc_name, chunk["text"], emb.tolist(), chunk["page_num"]),
        )
    conn.commit()
    cur.close()
    return len(all_chunks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdfs", nargs="*", help="PDF paths (default: data/pdfs/*.pdf)")
    args = parser.parse_args()

    pdf_dir = pathlib.Path(__file__).parent.parent / "data" / "pdfs"
    if args.pdfs:
        paths = [pathlib.Path(p) for p in args.pdfs]
    else:
        paths = sorted(pdf_dir.glob("*.pdf"))

    if not paths:
        print("No PDFs found. Run scripts/download_papers.py first.")
        sys.exit(1)

    print(f"Loading embedding model {EMBED_MODEL} ...")
    model = SentenceTransformer(EMBED_MODEL)

    print("Connecting to database ...")
    conn = get_db()

    total = 0
    for path in paths:
        print(f"Ingesting {path.name} ...", end=" ", flush=True)
        n = ingest_pdf(path, model, conn)
        print(f"{n} chunks")
        total += n

    conn.close()
    print(f"\nDone. {total} chunks total across {len(paths)} document(s).")


if __name__ == "__main__":
    main()
