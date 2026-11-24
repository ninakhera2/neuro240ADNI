#!/usr/bin/env bash
# Transformer v2 ablation: full FC rows and/or time-window FC augmentation, strictest deconfounding.
# Run from repo root:  bash scripts/run_transformer_v2.sh
set -euo pipefail
PY=.venv/bin/python
D="--model transformer --deconf scanner_agesex"
echo "=== A: fc_rows";              $PY -m src.models.train_roi $D --features fc_rows
echo "=== B: alff_fc + window 0.7";  $PY -m src.models.train_roi $D --features alff_fc --window 0.7
echo "=== C: fc_rows + window 0.7";  $PY -m src.models.train_roi $D --features fc_rows --window 0.7
