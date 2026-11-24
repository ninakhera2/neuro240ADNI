#!/usr/bin/env bash
# Resume the transformer v2 ablation: runs only variants whose metrics.csv is missing.
# Run from repo root:  bash scripts/resume_transformer_v2.sh
set -euo pipefail
PY=.venv/bin/python
D="--model transformer --deconf scanner_agesex"
run() { [ -f "outputs/deep/$1/metrics.csv" ] && echo "skip $1 (done)" || { echo "=== $1"; $PY -m src.models.train_roi $D "${@:2}"; }; }
run transformer_fc_rows_deconf-scanner_agesex                 --features fc_rows
run transformer_alff_fc_deconf-scanner_agesex_win0.7         --features alff_fc --window 0.7
run transformer_fc_rows_deconf-scanner_agesex_win0.7         --features fc_rows --window 0.7
