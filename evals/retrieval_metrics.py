"""Retrieval metrics: Recall@k and MRR (deterministic, no LLM)."""


def _retrieved_doc_ids(retrieved: list[dict]) -> list[int]:
    """Extract chunk_ids in retrieval order."""
    return [c["chunk_id"] for c in retrieved]


def recall_at_k(retrieved: list[dict], gold_chunk_ids: list[int], k: int) -> float:
    """
    Fraction of gold chunks that appear in the top-k retrieved.

    With a single gold chunk this is 0 or 1. With multiple gold chunks,
    it's the fraction found (e.g., 2 of 3 found in top-k → 0.667).
    """
    if not gold_chunk_ids:
        return 0.0
    top_k = set(_retrieved_doc_ids(retrieved)[:k])
    hits = sum(1 for gid in gold_chunk_ids if gid in top_k)
    return hits / len(gold_chunk_ids)


def reciprocal_rank(retrieved: list[dict], gold_chunk_ids: list[int]) -> float:
    """
    Reciprocal rank of the FIRST gold chunk that appears in retrieved.
    Returns 0.0 if no gold chunk is retrieved.
    """
    gold_set = set(gold_chunk_ids)
    for rank, cid in enumerate(_retrieved_doc_ids(retrieved), start=1):
        if cid in gold_set:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(per_question_retrieved: list[list[dict]], per_question_gold: list[list[int]]) -> float:
    """MRR averaged over a question set."""
    if not per_question_retrieved:
        return 0.0
    rrs = [reciprocal_rank(r, g) for r, g in zip(per_question_retrieved, per_question_gold)]
    return sum(rrs) / len(rrs)


def aggregate_recall(per_question_retrieved: list[list[dict]], per_question_gold: list[list[int]], k: int) -> float:
    """Mean Recall@k across a question set."""
    if not per_question_retrieved:
        return 0.0
    rec = [recall_at_k(r, g, k) for r, g in zip(per_question_retrieved, per_question_gold)]
    return sum(rec) / len(rec)
