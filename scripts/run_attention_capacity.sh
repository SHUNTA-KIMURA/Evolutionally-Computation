#!/bin/sh
# Plan only unless --execute is explicitly supplied.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
exec .venv/bin/python -m src.attention_capacity "$@"
