# Eval report — `hybrid_rerank_local`

- **Generated**: 2026-07-15T10:11:45
- **Questions**: 50
- **Runs**: 1

## Config

```yaml
name: hybrid_rerank_local
mode: hybrid
strategy: fixed
rerank: True
top_k: 5
judge_provider: local
judge_model: qwen3:4b-8k
ragas_metrics: ['faithfulness', 'answer_relevancy']
```

## Retrieval metrics (deterministic — single value)

| Metric | Value |
|---|---|
| recall@1 | 0.207 |
| recall@3 | 0.373 |
| recall@5 | 0.473 |
| recall@10 | 0.473 |
| mrr | 0.454 |

## Generation metrics (RAGAS, mean ± std over 1 run(s))

| Metric | Score |
|---|---|
