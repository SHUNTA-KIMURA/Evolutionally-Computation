#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
export MPLCONFIGDIR="$PWD/.mplconfig"
mkdir -p results
.venv/bin/python -m unittest discover -s tests -v > results/tests.log 2>&1
.venv/bin/python -m src.experiment --config configs/baseline.json --output results/baseline
.venv/bin/python -m src.visualization --input results/baseline --output figures/baseline
