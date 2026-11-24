#!/usr/bin/env bash
# Deep models with in-fold deconfounding (scanner maker + protocol + mean FD [+ age, sex]).
# Run from repo root after scripts/run_roi_models.sh:  bash scripts/run_roi_models_deconf.sh
set -euo pipefail
PY=.venv/bin/python
for model in gnn transformer cnn; do
  for feat in alff alff_fc; do
    echo "=== $model / $feat / scanner"; $PY -m src.models.train_roi --model $model --features $feat --deconf scanner
  done
  echo "=== $model / alff_fc / scanner_agesex"; $PY -m src.models.train_roi --model $model --features alff_fc --deconf scanner_agesex
done
