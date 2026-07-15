# SP5 — What's left, and exactly how to finish it

> Status as of **2026-07-15**. SP5 is committed at ~90%: harness ✅, calibration ✅ (90%
> agreement), full-set retrieval metrics ✅. **One deliverable remains: the full
> generation report** (faithfulness + answer_relevancy over 50 Q, `--runs 3`).
> This file supersedes `SP5_HANDOFF.md`.

## Why it's pending

Judging with the calibrated `qwen3:4b` (thinking) judge on the CPU laptop
(i5-7200U, 2 cores) measured **~24 min per RAGAS job** → **4–5 days** for the full
3-run report. The run was aborted at 45/100 jobs of pass 1 by choice; nothing is
wrong with the harness. Full post-mortem: `eval_reports/calibration_faithfulness.md`
→ "Attempt log".

Everything else is ready:
- Harness fixes are committed (judge timeout 1800 s, `max_workers=1`, judge
  `max_tokens` 4096, per-run score logging, generation-client timeout).
- The laptop already has all models pulled: `qwen3:4b`, `qwen3:4b-8k` (8k-ctx judge),
  `qwen3:4b-instruct` + `qwen3-inst-8k` (fast non-thinking generation model).
- Config `eval_data/configs/hybrid_rerank_local.yaml` points at `qwen3:4b-8k`.

## Option A — Gemini free tier as judge (recommended: $0, ~half a day)

1. Get a free API key: https://aistudio.google.com/apikey
2. **Recalibrate first** (the 90% claim is judge-specific — swap judge ⇒ re-verify).
   Gemini exposes an OpenAI-compatible endpoint, so no code changes:
   ```bash
   LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai \
   LLM_API_KEY=<GEMINI_KEY> \
   python eval.py --agreement eval_data/labels/hybrid_rerank_local_20260617_101918.yaml
   # (set judge_model in the config to e.g. gemini-2.5-flash-lite first)
   ```
   ~20–30 calls, minutes. Accept the judge if agreement ≥ 90%.
3. Run the full report — generation stays local (the system under test), judge = Gemini:
   ```bash
   LLM_BASE_URL=http://<laptop>:11434/v1 LLM_API_KEY=ollama LLM_MODEL=qwen3-inst-8k \
   python eval.py --config eval_data/configs/hybrid_rerank_local.yaml --runs 3
   ```
   (Judge base-url/model come from the config's `judge_*` keys; wire `judge_provider:
   local` + judge-specific env if needed — check `evals/ragas_runner.py::_build_judge`.)
4. Free-tier caps: ~10–15 requests/min; 2.5 Flash ≈ 250 req/day (full 3-run spec ≈ 500
   calls → use Flash-Lite ≈ 1000/day, or spread over 2 days, or `--runs 1`).

## Option B — Claude API as judge (~$5, same flow)

Same recalibrate-then-run flow as Option A. Needs `langchain-anthropic` and a small
`judge_provider: "anthropic"` branch in `evals/ragas_runner.py::_build_judge`
(RAGAS accepts any LangChain chat model). Cost for ~500 judge calls: Haiku 4.5 ≈ $2–3,
Sonnet 5 ≈ $4–5. API credits are separate from the Claude subscription
(platform.claude.com, min purchase ~$5).

## Option C — fix the GPU work laptop (`abhijeet-1`, 100.99.114.97)

Its CUDA failure (`device kernel image is invalid`) is usually fixable: update Ollama
(newer builds bundle wider CUDA arch support) or use the Vulkan backend. With any
working laptop GPU the full local 3-run spec is ~5–8 h. Power it on, get it on
Tailscale, then re-run the smoke test from the old handoff before the long run.

## Option D — brute force on the CPU laptop (no work, 4–5 days)

Relaunch the same command and leave both machines on (lid open, plugged in):
```bash
LLM_BASE_URL=http://<laptop-or-tunnel>:11434/v1 LLM_API_KEY=ollama LLM_MODEL=qwen3-inst-8k \
nohup python -u eval.py --config eval_data/configs/hybrid_rerank_local.yaml --runs 3 \
  > eval_reports/report_run_$(date +%Y%m%d_%H%M).log 2>&1 &
```
Expect a few NaN rows (30-min judge timeouts). Per-run scores print to the log as each
pass completes, so a crash after pass 1 still leaves usable numbers.

## Infra notes (what was torn down on 2026-07-15)

- The laptop's systemd Ollama binds `127.0.0.1` only and its runner **wedges after
  suspend/resume** (stuck "Stopping…", holds 4 GB RAM; needs `sudo systemctl restart
  ollama` — password required). Workaround used: user-owned instance on port **11435**
  (`OLLAMA_HOST=127.0.0.1:11435 OLLAMA_MODELS=/usr/share/ollama/.ollama/models
  OLLAMA_CONTEXT_LENGTH=8192 ollama serve`) + SSH tunnel
  (`ssh -N -L 11434:127.0.0.1:11435 abhijeet@100.68.64.85`). Both were stopped at
  wrap-up; recreate them for options A/C/D. Model pulls need the systemd instance
  (the shared model dir is read-only for the user instance).
- Laptop idle-suspend-on-AC was set back to `suspend` (was temporarily `nothing`).
  Re-disable for any long run:
  `gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type nothing`
- **Passwordless SSH desktop → laptop works** (`abhijeet@100.68.64.85`); that's how all
  of the above is automated. Claude can drive the whole thing again — just say so.

## When the report finally lands (step 4 of the old handoff)

1. Sanity-check the report for NaNs (judge JSON-parse failures / timeouts).
2. Mean faithfulness over 50 Q should be plausible vs the 10-Q calibration (~0.9+).
3. Append the numbers (mean ± std) to `eval_reports/calibration_faithfulness.md`
   under a "Full generation report" section; state that **faithfulness is the
   calibrated/trustworthy metric** and re-state the Q07 groundedness-vs-correctness
   caveat.
4. `git add -f` the report (eval_reports/ is gitignored) and commit. SP5 = 100%.
