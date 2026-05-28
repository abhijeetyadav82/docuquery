"""Markdown report writer for eval runs."""
import statistics
from datetime import datetime
from pathlib import Path


def _fmt(values: list[float]) -> str:
    """Format a list of floats as 'mean ± std' (or just 'mean' if single value)."""
    valid = [v for v in values if v == v]   # filter NaN
    if not valid:
        return "—"
    if len(valid) == 1:
        return f"{valid[0]:.3f}"
    mean = statistics.mean(valid)
    sd = statistics.stdev(valid) if len(valid) > 1 else 0.0
    return f"{mean:.3f} ± {sd:.3f}"


def write_report(
    out_dir: Path,
    config_name: str,
    config: dict,
    n_questions: int,
    n_runs: int,
    retrieval_metrics: dict[str, list[float]],   # metric → list of per-run scores
    generation_metrics: dict[str, list[float]],
    prompt_version: str | None = None,
) -> Path:
    """Write a markdown report to out_dir and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"{config_name}_{ts}.md"

    lines = []
    lines.append(f"# Eval report — `{config_name}`")
    lines.append("")
    lines.append(f"- **Generated**: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"- **Questions**: {n_questions}")
    lines.append(f"- **Runs**: {n_runs}")
    if prompt_version:
        lines.append(f"- **Prompt version**: `{prompt_version}`")
    lines.append("")
    lines.append("## Config")
    lines.append("")
    lines.append("```yaml")
    for k, v in config.items():
        lines.append(f"{k}: {v}")
    lines.append("```")
    lines.append("")
    lines.append("## Retrieval metrics (deterministic — single value)")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    for metric in ["recall@1", "recall@3", "recall@5", "recall@10", "mrr"]:
        if metric in retrieval_metrics:
            lines.append(f"| {metric} | {_fmt(retrieval_metrics[metric])} |")
    lines.append("")
    lines.append(f"## Generation metrics (RAGAS, mean ± std over {n_runs} run(s))")
    lines.append("")
    lines.append("| Metric | Score |")
    lines.append("|---|---|")
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if metric in generation_metrics:
            lines.append(f"| {metric} | {_fmt(generation_metrics[metric])} |")
    lines.append("")

    path.write_text("\n".join(lines))
    return path


def write_comparison(
    out_dir: Path,
    results: list[dict],
    prompt_version: str | None = None,
) -> Path:
    """Write a side-by-side comparison table across multiple configs.

    `results` is a list of dicts each with:
      - name: config name
      - retrieval: {metric: [scores]}
      - generation: {metric: [scores]}
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"comparison_{ts}.md"

    metrics = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr",
               "faithfulness", "answer_relevancy", "context_precision", "context_recall"]

    lines = []
    lines.append("# Config comparison")
    lines.append("")
    lines.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
    if prompt_version:
        lines.append(f"Prompt version (all rows): `{prompt_version}`")
    lines.append("")
    header = "| metric | " + " | ".join(r["name"] for r in results) + " |"
    sep = "|" + "---|" * (len(results) + 1)
    lines.append(header)
    lines.append(sep)

    for metric in metrics:
        row = [metric]
        for r in results:
            if metric in r["retrieval"]:
                row.append(_fmt(r["retrieval"][metric]))
            elif metric in r["generation"]:
                row.append(_fmt(r["generation"][metric]))
            else:
                row.append("—")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    path.write_text("\n".join(lines))
    return path
