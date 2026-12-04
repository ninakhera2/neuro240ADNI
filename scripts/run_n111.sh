#!/usr/bin/env bash
# Re-run the confound check, interpretability and transformer v2 ablation on the n=111 cohort
# (data/tables/cohort_final.csv after the 2026-12-04 high-motion exclusion). Same folds and settings as the
# n=117 runs; outputs go to outputs/n111/ so the n=117 results are kept.
# Run from repo root:  bash scripts/run_n111.sh
set -euo pipefail
PY=.venv/bin/python
O=outputs/n111
R="--roi_dir data/derivatives/roi_v2_n111"   # FC/ALFF subset to the 111 cohort subjects, in cohort order
mkdir -p $O/deep
echo "=== confound check";  $PY -m src.models.confound_check $R --n_perm 100 --out $O/confound_check
echo "=== interpretability"; $PY -m src.analysis.interpret $R --out $O/interpret --fig_dir $O/figures
D="--model transformer --deconf scanner_agesex $R"
echo "=== transformer A: fc_rows";             $PY -m src.models.train_roi $D --features fc_rows --out $O/deep/transformer_fc_rows
echo "=== transformer B: alff_fc + window 0.7"; $PY -m src.models.train_roi $D --features alff_fc --window 0.7 --out $O/deep/transformer_alff_fc_win0.7
echo "=== transformer C: fc_rows + window 0.7"; $PY -m src.models.train_roi $D --features fc_rows --window 0.7 --out $O/deep/transformer_fc_rows_win0.7
echo "=== done"
