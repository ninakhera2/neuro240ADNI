#!/usr/bin/env bash
# Full region-level pipeline after `light_preproc --atlas_ts --out data/derivatives/alff_v2`.
# Run from repo root:  bash scripts/run_roi_models.sh
set -euo pipefail
PY=.venv/bin/python

$PY -m src.features.parcellate --maps_dir data/derivatives/alff_v2 --out data/derivatives/roi_v2 --atlas schaefer200
$PY -m src.features.connectivity
$PY -m src.models.baselines --roi_dir data/derivatives/roi_v2 --atlas schaefer200 \
    --fc data/derivatives/roi_v2/schaefer200_fc.npz --n_perm 0 --out outputs/roi_baseline_v2
for model in gnn transformer cnn; do
  for feat in alff alff_fc; do
    echo "=== $model / $feat"
    $PY -m src.models.train_roi --model $model --features $feat
  done
done
