"""RAGAS wrapper — runs faithfulness, answer_relevancy, context_precision, context_recall.

Judge LLM is configurable:
  - judge_provider="groq"   → langchain-groq backed by GROQ_API_KEY (free, default)
  - judge_provider="openai" → langchain-openai backed by OPENAI_API_KEY (spec default; needs paid key)
  - judge_provider="local"  → langchain-openai pointed at LLM_BASE_URL (e.g. Ollama; free, no token limit)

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
    elif judge_provider == "local":
        # Local OpenAI-compatible server (LM Studio / liteinfer / Ollama). Qwen3 wraps
        # every reply in <think>…</think>, which breaks RAGAS's JSON parsing → NaN, so we
        # subclass ChatOpenAI to strip that block from each generation. Reasoning stays ON
        # (it's what makes the 4B a usable judge); only the tags are removed.
        import re as _re
        from langchain_openai import ChatOpenAI

        base_url = os.environ.get("LLM_BASE_URL")
        if not base_url:
            raise RuntimeError(
                "judge_provider=local requires LLM_BASE_URL in env "
                "(e.g. http://100.x.x.x:8010/v1 or http://localhost:11434/v1)."
            )
        model = judge_model or os.environ.get("LLM_MODEL", "qwen2.5:3b")
        _think = _re.compile(r"<think>.*?</think>", _re.DOTALL)

        class _ThinkStripChatOpenAI(ChatOpenAI):
            """Qwen3 judge wrapper. Force non-thinking mode (/no_think) — on a small/local
            card the reasoning pass overruns max_tokens (truncated JSON) and times out — then
            strip the residual <think></think> tags so RAGAS can parse the JSON underneath."""

            @staticmethod
            def _inject(messages):
                if not messages:
                    return messages
                last = messages[-1]
                if isinstance(last.content, str) and "/no_think" not in last.content:
                    messages = list(messages)
                    messages[-1] = last.model_copy(update={"content": last.content + "\n\n/no_think"})
                return messages

            def _clean(self, result):
                for gen in result.generations:
                    if isinstance(gen.message.content, str):
                        gen.message.content = _think.sub("", gen.message.content).strip()
                return result

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                return self._clean(super()._generate(self._inject(messages), stop=stop, run_manager=run_manager, **kwargs))

            async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
                return self._clean(await super()._agenerate(self._inject(messages), stop=stop, run_manager=run_manager, **kwargs))

        return _ThinkStripChatOpenAI(
            model=model,
            temperature=0.0,
            base_url=base_url,
            api_key=os.environ.get("LLM_API_KEY", "ollama"),
            # Thinking models spend most of the budget inside <think>; 2048 gets the JSON
            # verdict truncated (→ NaN rows). 4096 still fits in the 8k server context.
            max_tokens=4096,
            timeout=1800,
        )
    else:
        raise ValueError(f"Unknown judge_provider: {judge_provider}. Use 'groq', 'openai', or 'local'.")


def _build_embeddings():
    """Reuse sentence-transformers/all-MiniLM-L6-v2 for RAGAS embedding-based metrics."""
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def run_ragas(
    cases: list[dict],
    judge_provider: str = "groq",
    judge_model: str | None = None,
    metrics: list[str] | None = None,
) -> dict[str, float]:
    """
    Run RAGAS metrics on a list of cases.

    Each case is a dict with:
      - question: str
      - answer: str               (the predicted answer)
      - contexts: list[str]       (the retrieved chunk texts)
      - ground_truth: str         (the labeled correct answer)

    `metrics` selects which of faithfulness / answer_relevancy / context_precision /
    context_recall to run (default: all four). For the calibration loop, pass a subset
    (e.g. ["faithfulness", "answer_relevancy"]) to skip the slow context_* metrics.

    Returns a dict of metric_name → mean score over the cases.
    """
    df, selected = _evaluate_df(cases, judge_provider, judge_model, metrics)
    # `df` has one column per metric. Take the column means for the selected metrics.
    scores: dict[str, float] = {}
    for metric in selected:
        if metric in df.columns:
            col = df[metric].dropna()
            scores[metric] = float(col.mean()) if not col.empty else float("nan")
        else:
            scores[metric] = float("nan")
    return scores


def run_ragas_rows(
    cases: list[dict],
    judge_provider: str = "groq",
    judge_model: str | None = None,
    metrics: list[str] | None = None,
) -> list[dict]:
    """Like run_ragas but return PER-ROW scores (aligned to `cases` order) instead of means —
    used by the calibration dump so each question's judge score sits next to a human label."""
    df, selected = _evaluate_df(cases, judge_provider, judge_model, metrics)
    rows: list[dict] = []
    for i in range(len(cases)):
        row: dict = {}
        for metric in selected:
            v = df[metric].iloc[i] if (metric in df.columns and i < len(df)) else None
            row[metric] = float(v) if (v is not None and v == v) else None  # NaN -> None
        rows.append(row)
    return rows


def _evaluate_df(cases, judge_provider, judge_model, metrics):
    """Shared RAGAS run: build the dataset, run the selected metrics, return (per-row df, selected)."""
    # ragas 0.4.x hard-imports langchain_community.chat_models.vertexai, which was removed
    # in langchain-community 1.x. We never use VertexAI, so satisfy the dead import with a stub.
    import sys
    import types
    _vx = "langchain_community.chat_models.vertexai"
    if _vx not in sys.modules:
        try:
            __import__(_vx)
        except ModuleNotFoundError:
            stub = types.ModuleType(_vx)
            stub.ChatVertexAI = type("ChatVertexAI", (), {})
            sys.modules[_vx] = stub

    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.run_config import RunConfig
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

    # Optional metric subset (config: ragas_metrics) — calibration only needs faithfulness
    # (+ cheap answer_relevancy); skipping the slow context_* metrics keeps runs fast.
    _ALL = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    selected = metrics or list(_ALL)
    unknown = [m for m in selected if m not in _ALL]
    if unknown:
        raise ValueError(f"Unknown ragas_metrics {unknown}; choose from {list(_ALL)}.")

    # answer_relevancy asks the LLM for `strictness` completions in ONE call (n=3);
    # Groq's OpenAI-compatible API rejects n>1 ("'n' : number must be at most 1"),
    # NaN-ing every row. One reverse-question per row instead of three: same metric,
    # higher variance.
    if judge_provider == "groq":
        answer_relevancy.strictness = 1

    result = evaluate(
        dataset,
        metrics=[_ALL[m] for m in selected],
        llm=judge,
        embeddings=emb,
        # A local single-GPU server can't take RAGAS's default 16-way concurrency. On a
        # CPU-only server requests serialize, so concurrent workers just queue and blow
        # the timeout: one worker, and a timeout sized for ~10 min/call thinking models.
        run_config=RunConfig(timeout=1800, max_workers=1),
        raise_exceptions=False,
    )
    return result.to_pandas(), selected
