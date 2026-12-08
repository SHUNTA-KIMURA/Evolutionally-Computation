#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
export MPLCONFIGDIR="$PWD/.mplconfig"
mkdir -p results
.venv/bin/python -m unittest discover -s tests -v > results/tests.log 2>&1
.venv/bin/python -m src.momentum_experiment --config configs/momentum.json --output results/momentum
.venv/bin/python scripts/validate_momentum.py --input results/momentum
.venv/bin/python -m src.local_search_comparison
