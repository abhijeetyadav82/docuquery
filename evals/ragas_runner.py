"""RAGAS wrapper — runs faithfulness, answer_relevancy, context_precision, context_recall.

Judge LLM is configurable:
  - judge_provider="groq"   → langchain-groq backed by GROQ_API_KEY (free, default)
  - judge_provider="openai" → langchain-openai backed by OPENAI_API_KEY (spec default; needs paid key)

Embeddings (used by answer_relevancy + context_precision) reuse
sentence-transformers/all-MiniLM-L6-v2 from the main pipeline for consistency.

RAGAS is imported lazily inside the function so the rest of the eval CLI
(retrieval metrics, report) still works if ragas isn't installed yet.
"""
import os


def _build_judge(judge_provider: str, judge_model: str | None):
    if judge_provider == "groq":
        from langchain_groq import ChatGroq
        model = judge_model or "llama-3.3-70b-versatile"
        return ChatGroq(model=model, temperature=0.0)
    elif judge_provider == "openai":
        from langchain_openai import ChatOpenAI
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("judge_provider=openai requires OPENAI_API_KEY in env.")
        model = judge_model or "gpt-4o-mini"
        return ChatOpenAI(model=model, temperature=0.0)
    else:
        raise ValueError(f"Unknown judge_provider: {judge_provider}. Use 'groq' or 'openai'.")


def _build_embeddings():
    """Reuse sentence-transformers/all-MiniLM-L6-v2 for RAGAS embedding-based metrics."""
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def run_ragas(
    cases: list[dict],
    judge_provider: str = "groq",
    judge_model: str | None = None,
) -> dict[str, float]:
    """
    Run the 4 RAGAS metrics on a list of cases.

    Each case is a dict with:
      - question: str
      - answer: str               (the predicted answer)
      - contexts: list[str]       (the retrieved chunk texts)
      - ground_truth: str         (the labeled correct answer)

    Returns a dict of metric_name → mean score over the cases.
    """
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from datasets import Dataset

    judge = LangchainLLMWrapper(_build_judge(judge_provider, judge_model))
    emb = LangchainEmbeddingsWrapper(_build_embeddings())

    dataset = Dataset.from_list([
        {
            "question": c["question"],
            "answer": c["answer"],
            "contexts": c["contexts"],
            "ground_truth": c["ground_truth"],
        }
        for c in cases
    ])

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge,
        embeddings=emb,
        raise_exceptions=False,
    )

    # `result` is a RAGAS Result object; .scores is a list of per-row dicts.
    # Take the column means.
    df = result.to_pandas()
    scores: dict[str, float] = {}
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if metric in df.columns:
            scores[metric] = float(df[metric].dropna().mean()) if not df[metric].dropna().empty else float("nan")
        else:
            scores[metric] = float("nan")
    return scores
