#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
/bin/sh scripts/run_baseline.sh
.venv/bin/python scripts/validate_results.py --input results/baseline
/bin/sh scripts/run_sa.sh
/bin/sh scripts/run_momentum.sh
/bin/sh scripts/run_attention.sh
