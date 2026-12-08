#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
export MPLCONFIGDIR="$PWD/.mplconfig"
mkdir -p results
.venv/bin/python -m unittest discover -s tests -v > results/tests.log 2>&1
.venv/bin/python -m src.sa_experiment --config configs/sa.json --output results/sa
.venv/bin/python scripts/validate_results.py --input results/sa
.venv/bin/python -m src.sa_comparison
