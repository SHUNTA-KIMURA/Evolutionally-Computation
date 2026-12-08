#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
export MPLCONFIGDIR="$PWD/.mplconfig"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results
.venv/bin/python -m unittest discover -s tests -v > results/tests.log 2>&1
.venv/bin/python -m src.attention_experiment --config configs/attention.json --output results/attention
.venv/bin/python scripts/validate_attention.py --input results/attention
.venv/bin/python -m src.attention_comparison
