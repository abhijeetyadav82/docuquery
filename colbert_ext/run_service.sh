#!/usr/bin/env bash
# Start the ColBERT sidecar (SP7). ninja must be on PATH for the one-time
# C++ extension JIT compile, hence the PATH prefix.
set -euo pipefail
cd "$(dirname "$0")/.."
PATH="$PWD/venv-colbert/bin:$PATH" exec ./venv-colbert/bin/python colbert_ext/service.py
