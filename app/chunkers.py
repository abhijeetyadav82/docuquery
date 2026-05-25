"""
Three chunking strategies for SP2 comparison.

Each strategy returns a list of dicts:
    {"text": str, "page_num": int}
"""
from __future__ import annotations
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# ── Strategy 1: Fixed-size ────────────────────────────────────────────────────

def fixed_chunks(text: str, page_num: int) -> list[dict]:
    """1000-char windows with 200-char overlap. SP1 baseline."""
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start : start + CHUNK_SIZE]
        if piece.strip():
            chunks.append({"text": piece, "page_num": page_num})
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# ── Strategy 2: Recursive ────────────────────────────────────────────────────

_SEPARATORS = ["\n\n", "\n", ". ", " "]


def _recursive_split(text: str, separators: list[str], max_size: int) -> list[str]:
    if len(text) <= max_size:
        return [text] if text.strip() else []

    sep = separators[0]
    remaining_seps = separators[1:]

    parts = text.split(sep)
    result: list[str] = []
    current = ""

    for part in parts:
        candidate = current + (sep if current else "") + part
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current.strip():
                if len(current) > max_size and remaining_seps:
                    result.extend(_recursive_split(current, remaining_seps, max_size))
                else:
                    result.append(current)
            current = part

    if current.strip():
        if len(current) > max_size and remaining_seps:
            result.extend(_recursive_split(current, remaining_seps, max_size))
        else:
            result.append(current)

    return result


def recursive_chunks(text: str, page_num: int) -> list[dict]:
    """Split on \\n\\n → \\n → '. ' → ' ', never exceeding CHUNK_SIZE."""
    pieces = _recursive_split(text, _SEPARATORS, CHUNK_SIZE)
    return [{"text": p, "page_num": page_num} for p in pieces if p.strip()]


# ── Strategy 3: Semantic ─────────────────────────────────────────────────────

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    sentences = _SENTENCE_RE.split(text)
    return [s.strip() for s in sentences if s.strip()]


def semantic_chunks(
    text: str,
    page_num: int,
    model: "SentenceTransformer",
    sim_threshold: float = 0.5,
    max_chunk_size: int = CHUNK_SIZE,
) -> list[dict]:
    """
    Group adjacent sentences into chunks; cut when cosine similarity between
    consecutive sentences drops below sim_threshold OR accumulated text
    exceeds max_chunk_size.
    """
    import numpy as np

    sentences = _split_sentences(text)
    if not sentences:
        return []
    if len(sentences) == 1:
        return [{"text": sentences[0], "page_num": page_num}]

    embeddings = model.encode(sentences, show_progress_bar=False, batch_size=64,
                               normalize_embeddings=True)

    chunks: list[dict] = []
    current_sentences: list[str] = [sentences[0]]
    current_len = len(sentences[0])

    for i in range(1, len(sentences)):
        sim = float(np.dot(embeddings[i - 1], embeddings[i]))
        accumulated = current_len + 1 + len(sentences[i])

        if sim < sim_threshold or accumulated > max_chunk_size:
            chunk_text = " ".join(current_sentences)
            if chunk_text.strip():
                chunks.append({"text": chunk_text, "page_num": page_num})
            current_sentences = [sentences[i]]
            current_len = len(sentences[i])
        else:
            current_sentences.append(sentences[i])
            current_len = accumulated

    if current_sentences:
        chunk_text = " ".join(current_sentences)
        if chunk_text.strip():
            chunks.append({"text": chunk_text, "page_num": page_num})

    return chunks
