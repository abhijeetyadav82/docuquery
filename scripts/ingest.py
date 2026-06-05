"""
Ingest PDFs into pgvector.

Usage:
    python scripts/ingest.py                           # fixed strategy, all PDFs
    python scripts/ingest.py --strategy recursive      # recursive chunking
    python scripts/ingest.py --strategy semantic       # semantic chunking
    python scripts/ingest.py --strategy all            # run all 3 strategies
    python scripts/ingest.py path/to/file.pdf          # single file, fixed
    python scripts/ingest.py --strategy recursive path/to/file.pdf
"""
import os
import re
import sys
import pathlib
import argparse
import unicodedata

from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

import psycopg2
from pgvector.psycopg2 import register_vector
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from app.chunkers import fixed_chunks, recursive_chunks, semantic_chunks

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
STRATEGIES = ["fixed", "recursive", "semantic"]

# ── Text cleaning (added post-SP4: raw pypdf produced figure-label salad,
#    ligatures, and math mojibake — see compare_hybrid Q01/Q07) ──────────────
CONTROL_TOKENS = ("<pad>", "<EOS>", "<unk>", "<s>", "</s>")
MIN_PAGE_CHARS = 60      # drop near-empty pages after cleaning
MIN_ALPHA_RATIO = 0.5    # drop pages that are mostly symbols / math glyphs


def is_figure_page(raw: str) -> bool:
    """Attention-visualization figures embed model tokens (<pad>/<EOS>) as
    axis labels; such pages are figure-label salad, not content."""
    return any(tok in raw for tok in ("<pad>", "<EOS>"))


def _alpha_ratio(text: str) -> float:
    return sum(c.isalpha() or c.isspace() for c in text) / len(text) if text else 0.0


def clean_text(raw: str) -> str:
    """NFKC normalize (ﬁ→fi, 𝑁→N), strip control tokens, and collapse the
    one-word-per-line whitespace pypdf emits for positioned glyphs."""
    text = unicodedata.normalize("NFKC", raw)
    for tok in CONTROL_TOKENS:
        text = text.replace(tok, " ")
    return re.sub(r"\s+", " ", text).strip()


def get_db():
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    register_vector(conn)
    return conn


def extract_pages(pdf_path: pathlib.Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        raw = (page.extract_text() or "").replace("\x00", "")
        if is_figure_page(raw):                      # skip attention-viz / token-label pages
            continue
        text = clean_text(raw)
        if len(text) < MIN_PAGE_CHARS or _alpha_ratio(text) < MIN_ALPHA_RATIO:
            continue                                 # drop near-empty / mostly-symbol pages
        pages.append((i, text))
    return pages


def chunk_page(text: str, page_num: int, strategy: str, model: SentenceTransformer) -> list[dict]:
    if strategy == "fixed":
        return fixed_chunks(text, page_num)
    elif strategy == "recursive":
        return recursive_chunks(text, page_num)
    elif strategy == "semantic":
        return semantic_chunks(text, page_num, model)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def ingest_pdf(
    pdf_path: pathlib.Path,
    strategy: str,
    model: SentenceTransformer,
    conn,
) -> int:
    doc_name = pdf_path.stem
    pages = extract_pages(pdf_path)
    if not pages:
        print(f"  [warn] no text extracted from {pdf_path.name}")
        return 0

    all_chunks = []
    for page_num, page_text in pages:
        all_chunks.extend(chunk_page(page_text, page_num, strategy, model))

    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=False, batch_size=64)

    cur = conn.cursor()
    cur.execute(
        "DELETE FROM chunks WHERE document_name = %s AND strategy = %s",
        (doc_name, strategy),
    )
    for chunk, emb in zip(all_chunks, embeddings):
        cur.execute(
            """INSERT INTO chunks (document_name, chunk_text, embedding, page_num, strategy)
               VALUES (%s, %s, %s, %s, %s)""",
            (doc_name, chunk["text"], emb.tolist(), chunk["page_num"], strategy),
        )
    conn.commit()
    cur.close()
    return len(all_chunks)


def run_strategy(strategy: str, paths: list[pathlib.Path], model: SentenceTransformer, conn):
    print(f"\n── strategy: {strategy} ──")
    total = 0
    for path in paths:
        print(f"  {path.name} ...", end=" ", flush=True)
        n = ingest_pdf(path, strategy, model, conn)
        print(f"{n} chunks")
        total += n
    print(f"  total: {total} chunks")
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy",
        choices=STRATEGIES + ["all"],
        default="fixed",
        help="Chunking strategy (default: fixed)",
    )
    parser.add_argument("pdfs", nargs="*", help="PDF paths (default: data/pdfs/*.pdf)")
    args = parser.parse_args()

    pdf_dir = pathlib.Path(__file__).parent.parent / "data" / "pdfs"
    paths = [pathlib.Path(p) for p in args.pdfs] if args.pdfs else sorted(pdf_dir.glob("*.pdf"))

    if not paths:
        print("No PDFs found. Run scripts/download_papers.py first.")
        sys.exit(1)

    print(f"Loading embedding model {EMBED_MODEL} ...")
    model = SentenceTransformer(EMBED_MODEL)

    print("Connecting to database ...")
    conn = get_db()

    strategies_to_run = STRATEGIES if args.strategy == "all" else [args.strategy]
    for strategy in strategies_to_run:
        run_strategy(strategy, paths, model, conn)

    conn.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
