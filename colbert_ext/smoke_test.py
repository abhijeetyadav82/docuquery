"""Toy end-to-end check: index 4 tiny docs, search, print ranked ids."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import colbert_ext.compat  # noqa: F401  (must precede ragatouille)

from ragatouille import RAGPretrainedModel

docs = [
    "The Transformer uses scaled dot-product attention: softmax(QK^T / sqrt(dk)) V.",
    "FlashAttention is an IO-aware exact attention algorithm using tiling.",
    "Redis is an in-memory key-value store often used for caching.",
    "PostgreSQL is a relational database; pgvector adds vector similarity search.",
]
ids = ["doc-attn", "doc-flash", "doc-redis", "doc-pg"]

model = RAGPretrainedModel.from_pretrained("colbert-ir/colbertv2.0")
model.index(
    collection=docs,
    document_ids=ids,
    index_name="smoke",
    split_documents=False,
    use_faiss=True,
)
results = model.search("how is attention computed?", k=2)
print("RESULTS:", [(r["document_id"], round(r["score"], 2)) for r in results])
assert results[0]["document_id"] == "doc-attn", "wrong top hit"
print("SMOKE TEST PASSED")
