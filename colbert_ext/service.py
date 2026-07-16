"""SP7 — ColBERT retrieval sidecar.

The main app's venv (transformers 5.x / ragas stack) and RAGatouille's venv
(transformers 4.x / colbert-ai) can't coexist in one process, so ColBERT runs
as a tiny HTTP sidecar in its own venv and `app.pipeline.retrieve_colbert()`
calls it over localhost.

Start with:
    ./colbert_ext/run_service.sh          # port 8010

API:
    GET  /health           → {"status": "ok", "index": "..."}
    POST /search           {"question": str, "k": int}
                           → {"results": [{"chunk_id": int, "score": float}]}
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import colbert_ext.compat  # noqa: F401  (must precede ragatouille)

from flask import Flask, jsonify, request
from ragatouille import RAGPretrainedModel

INDEX_PATH = ROOT / ".ragatouille" / "colbert" / "indexes" / "docuquery_sp7"
PORT = 8010

if not INDEX_PATH.exists():
    sys.exit(f"No index at {INDEX_PATH} — run colbert_ext/build_index.py first.")

print(f"Loading ColBERT index from {INDEX_PATH} ...")
model = RAGPretrainedModel.from_index(str(INDEX_PATH))
# Warm-up query: triggers searcher init + one-time C++ extension JIT compile.
model.search("warmup", k=1)
print("Ready.")

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "index": INDEX_PATH.name})


@app.post("/search")
def search():
    body = request.get_json(force=True)
    question = (body.get("question") or "").strip()
    k = int(body.get("k", 5))
    if not question:
        return jsonify({"error": "question cannot be empty"}), 400
    results = model.search(question, k=k)
    return jsonify({
        "results": [
            {"chunk_id": int(r["document_id"]), "score": float(r["score"])}
            for r in results
        ]
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=PORT)
