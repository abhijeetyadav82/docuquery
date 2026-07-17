"""
DocuQuery eval CLI — SP5.

Usage:
    python eval.py --config eval_data/configs/baseline.yaml
    python eval.py --config eval_data/configs/hybrid.yaml --runs 3
    python eval.py --compare eval_data/configs/*.yaml --runs 3
    python eval.py --no-ragas --config eval_data/configs/baseline.yaml   # retrieval metrics only

The CLI loads the same pipeline as the FastAPI server (app.pipeline) and
runs each labeled question through it. Retrieval metrics (Recall@k, MRR) are
computed deterministically from chunk_ids. Generation metrics (faithfulness,
answer_relevancy, context_precision, context_recall) are computed by RAGAS.

RAGAS is non-deterministic — use --runs 3 to get mean ± std for the
generation metrics. Retrieval metrics are reported once.
"""
import argparse
import os
import pathlib
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
load_dotenv(pathlib.Path(__file__).parent / ".env")

import yaml

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))

from app.pipeline import load_resources, retrieve, generate
from app.prompts import PROMPT_VERSION
from evals.retrieval_metrics import aggregate_recall, mean_reciprocal_rank
from evals.report import write_report, write_comparison


REPORT_DIR = ROOT / "eval_reports"
LABELS_DIR = ROOT / "eval_data" / "labels"


def load_config(path: pathlib.Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_qa_set(path: pathlib.Path) -> list[dict]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return data.get("questions", [])


def run_retrieval_pass(qa_set: list[dict], config: dict, resources: dict, with_answers: bool = True) -> list[dict]:
    """For each question, retrieve chunks (+ generate an answer unless retrieval-only).

    `with_answers=False` (--no-ragas) skips the LLM entirely — retrieval metrics
    only need chunk ids, and generation is the expensive part of the token budget.
    """
    cases = []
    for q in qa_set:
        chunks = retrieve(
            question=q["question"],
            top_k=config["top_k"],
            mode=config["mode"],
            strategy=config["strategy"],
            rerank=config["rerank"],
            resources=resources,
            papers=config.get("papers"),
        )
        answer = generate(q["question"], chunks, resources) if with_answers else ""
        cases.append({
            "id": q["id"],
            "question": q["question"],
            "ground_truth": q.get("ground_truth_answer", ""),
            "gold_chunk_ids": q.get("gold_chunk_ids") or [],
            "retrieved": chunks,
            "answer": answer,
            "contexts": [c["chunk_text"] for c in chunks],
        })
    return cases


def compute_retrieval_metrics(cases: list[dict]) -> dict[str, list[float]]:
    """Recall@k for k=1,3,5,10 and MRR. Returns dict[metric, [single_value]] for shape parity."""
    retrieved = [c["retrieved"] for c in cases]
    gold = [c["gold_chunk_ids"] for c in cases]

    have_gold = any(g for g in gold)
    if not have_gold:
        print("  [warn] no gold_chunk_ids set in qa_set — retrieval metrics will be 0.")

    out: dict[str, list[float]] = {}
    for k in [1, 3, 5, 10]:
        out[f"recall@{k}"] = [aggregate_recall(retrieved, gold, k)]
    out["mrr"] = [mean_reciprocal_rank(retrieved, gold)]
    return out


def compute_generation_metrics(cases: list[dict], config: dict, n_runs: int) -> dict[str, list[float]]:
    """Run RAGAS n_runs times, collecting per-run scores per metric."""
    from evals.ragas_runner import run_ragas
    ragas_cases = [
        {
            "question": c["question"],
            "answer": c["answer"],
            "contexts": c["contexts"],
            "ground_truth": c["ground_truth"],
        }
        for c in cases
    ]
    per_metric: dict[str, list[float]] = {}
    for run_idx in range(n_runs):
        print(f"  RAGAS run {run_idx + 1}/{n_runs} ...")
        scores = run_ragas(
            ragas_cases,
            judge_provider=config.get("judge_provider", "groq"),
            judge_model=config.get("judge_model"),
            metrics=config.get("ragas_metrics"),
        )
        for k, v in scores.items():
            per_metric.setdefault(k, []).append(v)
    return per_metric


def evaluate_config(config_path: pathlib.Path, qa_path: pathlib.Path, n_runs: int, run_ragas: bool, resources: dict, judge_overrides: dict | None = None, limit: int | None = None) -> dict:
    config = load_config(config_path)
    # CLI --judge-provider/--judge-model beat the config file — lets the same committed
    # configs run against Groq or a local server without editing yaml.
    config.update({k: v for k, v in (judge_overrides or {}).items() if v})
    qa_set = load_qa_set(qa_path)
    if limit:
        qa_set = qa_set[:limit]
    print(f"\n══ Config: {config['name']} ({len(qa_set)} questions, {n_runs} RAGAS run(s)) ══")

    cases = run_retrieval_pass(qa_set, config, resources, with_answers=run_ragas)
    retrieval_metrics = compute_retrieval_metrics(cases)

    generation_metrics: dict[str, list[float]] = {}
    if run_ragas:
        try:
            generation_metrics = compute_generation_metrics(cases, config, n_runs)
        except ImportError as e:
            print(f"  [error] RAGAS not installed: {e}")
            print("  Install with: pip install ragas datasets langchain-groq langchain-huggingface langchain-openai")
            print("  Continuing with retrieval metrics only.")

    report_path = write_report(
        REPORT_DIR, config["name"], config, len(qa_set), n_runs,
        retrieval_metrics, generation_metrics, prompt_version=PROMPT_VERSION,
    )
    print(f"  → wrote {report_path.relative_to(ROOT)}")

    return {"name": config["name"], "retrieval": retrieval_metrics, "generation": generation_metrics}


def run_calibration_dump(config_path: pathlib.Path, qa_path: pathlib.Path, resources: dict, limit: int | None) -> pathlib.Path:
    """Write a per-question calibration file: each question's generated answer + the judge's
    faithfulness score, with a blank human_pass to fill. This is the input to the
    critique-shadowing loop — label by hand, then --agreement measures judge↔human match."""
    import datetime
    from evals.ragas_runner import run_ragas_rows

    config = load_config(config_path)
    qa_set = load_qa_set(qa_path)
    if limit:
        qa_set = qa_set[:limit]
    print(f"\n══ Calibration dump: {config['name']} ({len(qa_set)} questions) ══")

    cases = run_retrieval_pass(qa_set, config, resources, with_answers=True)
    rows = run_ragas_rows(
        [{"question": c["question"], "answer": c["answer"], "contexts": c["contexts"], "ground_truth": c["ground_truth"]} for c in cases],
        judge_provider=config.get("judge_provider", "groq"),
        judge_model=config.get("judge_model"),
        metrics=["faithfulness"],
    )

    items = []
    for c, r in zip(cases, rows):
        items.append({
            "id": c["id"],
            "question": c["question"],
            "answer": c["answer"],
            "judge_faithfulness": r.get("faithfulness"),
            "human_pass": None,   # <-- fill: true (grounded) or false (hallucinated)
        })

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = LABELS_DIR / f"{config['name']}_{ts}.yaml"
    doc = {
        "config": config["name"],
        "metric": "faithfulness",
        "threshold": 0.5,   # judge_pass = judge_faithfulness >= threshold
        "items": items,
    }
    with open(out, "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True, width=100)
    print(f"  → wrote {out.relative_to(ROOT)}")
    print("  Now set human_pass: true/false for each item, then run:")
    print(f"    python eval.py --agreement {out.relative_to(ROOT)}")
    return out


def compute_agreement(label_path: pathlib.Path) -> None:
    """Read a labeled calibration file and report judge↔human agreement (the >90% target)."""
    with open(label_path) as f:
        doc = yaml.safe_load(f)
    thr = float(doc.get("threshold", 0.5))
    items = doc.get("items", [])
    labeled = [it for it in items if it.get("human_pass") is not None]
    if not labeled:
        print(f"ERROR: no human_pass labels set in {label_path}. Fill them in first.")
        sys.exit(1)

    tp = tn = fp = fn = 0
    for it in labeled:
        jf = it.get("judge_faithfulness")
        judge_pass = jf is not None and float(jf) >= thr
        human_pass = bool(it["human_pass"])
        if judge_pass and human_pass:
            tp += 1
        elif not judge_pass and not human_pass:
            tn += 1
        elif judge_pass and not human_pass:
            fp += 1
        else:
            fn += 1

    n = len(labeled)
    agree = tp + tn
    print(f"\n══ Calibration agreement: {label_path} ══")
    print(f"  threshold:  judge_pass = faithfulness >= {thr}")
    print(f"  labeled:    {n}/{len(items)} items (unlabeled skipped)")
    verdict = "✓ ≥90%" if agree / n >= 0.9 else "✗ < 90% — revise the judge prompt or threshold"
    print(f"  agreement:  {agree}/{n} = {agree / n:.0%}   {verdict}")
    print(f"  confusion:  judge✓human✓={tp}  judge✗human✗={tn}  "
          f"judge✓human✗={fp} (too lenient)  judge✗human✓={fn} (too strict)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=pathlib.Path, help="Path to a config yaml")
    parser.add_argument("--compare", type=pathlib.Path, nargs="+", help="Compare multiple configs in one run")
    parser.add_argument("--qa-set", type=pathlib.Path, default=ROOT / "eval_data" / "qa_set.yaml")
    parser.add_argument("--runs", type=int, default=1, help="RAGAS runs per config (spec calls for 3)")
    parser.add_argument("--no-ragas", action="store_true", help="Skip RAGAS — retrieval metrics only")
    parser.add_argument("--judge-provider", choices=["groq", "openai", "local"], help="Override judge_provider from the config")
    parser.add_argument("--judge-model", help="Override judge_model from the config")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N questions (budget / smoke tests)")
    parser.add_argument("--calibrate", action="store_true", help="Write a per-question calibration file (faithfulness + blank human_pass) for --config")
    parser.add_argument("--agreement", type=pathlib.Path, help="Read a labeled calibration file and report judge↔human agreement")
    args = parser.parse_args()

    # Agreement check reads a labeled file — no models/DB needed, so handle it and exit.
    if args.agreement:
        compute_agreement(args.agreement)
        return

    if not args.config and not args.compare:
        parser.error("Pass --config, --compare, or --agreement.")

    args.qa_set = args.qa_set.resolve()
    qa_set = load_qa_set(args.qa_set)
    if not qa_set:
        print(f"ERROR: empty QA set at {args.qa_set}")
        sys.exit(1)
    print(f"Loaded {len(qa_set)} questions from {args.qa_set.relative_to(ROOT)}")

    # The reranker is heavy — only load it if any config needs it.
    config_paths = args.compare if args.compare else [args.config]
    need_reranker = any(load_config(p).get("rerank", False) for p in config_paths)
    resources = load_resources(load_reranker=need_reranker)

    if args.calibrate:
        if not args.config:
            parser.error("--calibrate requires --config (a single config).")
        run_calibration_dump(args.config, args.qa_set, resources, limit=args.limit)
        resources["db"].close()
        print("\nDone.")
        return

    results = []
    for config_path in config_paths:
        result = evaluate_config(
            config_path, args.qa_set, args.runs, not args.no_ragas, resources,
            judge_overrides={"judge_provider": args.judge_provider, "judge_model": args.judge_model},
            limit=args.limit,
        )
        results.append(result)

    if args.compare and len(results) > 1:
        comp_path = write_comparison(REPORT_DIR, results, prompt_version=PROMPT_VERSION)
        print(f"\n→ Comparison: {comp_path.relative_to(ROOT)}")

    resources["db"].close()
    print("\nDone.")


if __name__ == "__main__":
    main()
