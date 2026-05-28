# ColBERT sidecar (SP7)

The main DocuQuery app runs on Python 3.14, but RAGatouille's `voyager`
dependency has no 3.14 wheels and no source dist. To unblock SP7 we run
ColBERT in a separate Python 3.12 interpreter and call it over HTTP.

```
Main app (3.14)             ColBERT sidecar (3.12)
─────────────────           ──────────────────────
FastAPI :8000     ────▶     FastAPI :8001
mode=colbert      HTTP      ragatouille / PLAID
                            .ragatouille/colbert/indexes/
```

## Setup (one-time, ~10 minutes)

### Option A — `uv` (recommended; handles Python 3.12 install)

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# From the docuquery project root
cd ~/projects/llm/docuquery
uv venv --python 3.12 venv-colbert
source venv-colbert/bin/activate
pip install -r colbert_server/requirements.txt
```

### Option B — system Python 3.12

```bash
sudo apt install python3.12 python3.12-venv     # Ubuntu 22.04+ via deadsnakes if needed
cd ~/projects/llm/docuquery
python3.12 -m venv venv-colbert
source venv-colbert/bin/activate
pip install -r colbert_server/requirements.txt
```

## Build the index (one-time after ingest)

```bash
source venv-colbert/bin/activate
python colbert_server/build_index.py
```

Defaults: indexes the `fixed` strategy chunks for two papers
(`attention_is_all_you_need`, `lora`). The bound is deliberate —
ColBERT's index is ~100× larger than a single-vector index per the spec.

After it finishes:
```bash
du -sh .ragatouille/    # measure storage; paste into the top-level README
```

To index a different set of papers:
```bash
python colbert_server/build_index.py --papers attention_is_all_you_need flashattention
```

## Run the server

```bash
source venv-colbert/bin/activate
python colbert_server/server.py    # listens on :8001
```

Override port/host with `COLBERT_HOST` / `COLBERT_PORT` env vars.

## Wire-up to the main app

From the *main* venv (3.14), `mode=colbert` is now a valid retrieval mode:

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is multi-head attention?", "mode": "colbert", "rerank": false}'
```

Or via the eval CLI:
```bash
TOKENIZERS_PARALLELISM=false python eval.py \
  --compare eval_data/configs/baseline.yaml \
            eval_data/configs/hybrid.yaml \
            eval_data/configs/hybrid_rerank.yaml \
            eval_data/configs/colbert.yaml \
  --runs 3
```

`COLBERT_URL` defaults to `http://localhost:8001`; override via env in `.env`.

## Caveats

- **Retrieval scope mismatch**: ColBERT only knows the 2 papers it indexed.
  Questions whose answers live in the other 3 papers will retrieve nothing
  relevant. This is expected — the SP7 comparison is a *capability demo*,
  not an apples-to-apples corpus comparison. Note this in your README writeup.
- **Sidecar must be running**: the main app raises a clear runtime error
  (not a 500) with restart instructions if `mode=colbert` is requested while
  the sidecar is down.
- **Index storage**: see `du -sh .ragatouille/` after build. Spec calls out
  ~100× single-vector size; measure your actual ratio for the writeup.
