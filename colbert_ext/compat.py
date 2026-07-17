"""Import-time stubs so RAGatouille 0.0.9 loads on Python 3.14.

Import this module BEFORE `ragatouille`.

Two of RAGatouille's dependencies cannot be installed here and are only used
on code paths SP7 never touches:

- `voyager` (Spotify HNSW lib): no Python 3.14 distribution exists. Only used
  by `SimpleMiner` for hard-negative mining during *training*.
- legacy `langchain` 0.x: broken on Python 3.14 (pydantic-v1-era annotation
  evaluation). Only `BaseDocumentCompressor` is imported, solely so
  `as_langchain_document_compressor()` can exist. Modern `langchain-core`
  (installed) covers every other langchain_core import for real.
- `llama_index`: only used for its optional sentence splitter; we always index
  pre-chunked text from Postgres, so the splitter is never called.

Indexing and search go through Stanford colbert-ai + faiss, which are real
installs — nothing stubbed on the retrieval path.
"""
import sys
import types


def _stub_module(name: str, **attrs) -> None:
    if name in sys.modules:
        return
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    parent_name, _, child = name.rpartition(".")
    if parent_name:
        _stub_module(parent_name)
        setattr(sys.modules[parent_name], child, mod)


class _VoyagerIndex:  # pragma: no cover — training-only path
    def __init__(self, *a, **kw):
        raise RuntimeError("voyager is stubbed on Python 3.14; training/negative mining is unavailable")


class _Space:
    Cosine = "cosine"
    Euclidean = "euclidean"
    InnerProduct = "ip"


class _StorageDataType:
    Float32 = "float32"
    Float8 = "float8"
    E4M3 = "e4m3"


class BaseDocumentCompressor:  # plain stand-in; never instantiated in SP7
    def __init__(self, *a, **kw):
        pass


class _SentenceSplitter:  # pragma: no cover — never called (split_documents=False)
    def __init__(self, *a, **kw):
        raise RuntimeError("llama_index is stubbed; index with pre-chunked documents only")


class _LlamaDocument:
    def __init__(self, *a, **kw):
        raise RuntimeError("llama_index is stubbed; index with pre-chunked documents only")


def install() -> None:
    _stub_module("voyager", Index=_VoyagerIndex, Space=_Space, StorageDataType=_StorageDataType)
    _stub_module(
        "langchain.retrievers.document_compressors.base",
        BaseDocumentCompressor=BaseDocumentCompressor,
    )
    # preprocessors.py does `from llama_index import Document` first (pre-0.10
    # layout), falling back to llama_index.core — stubbing the first path wins.
    _stub_module("llama_index", Document=_LlamaDocument)
    _stub_module("llama_index.text_splitter", SentenceSplitter=_SentenceSplitter)


install()
