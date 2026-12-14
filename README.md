# NEURO240: Predicting Alzheimer's Disease Severity from Resting-State fMRI

Course project for NEURO 240, Fall 2026 (educational use only). The project predicts **CDR-SB** and **CN / MCI / AD** diagnosis from ADNI resting-state fMRI. It compares two kinds of input: voxelwise or regional ALFF/fALFF, and Schaefer-200 functional connectivity (FC). Each is tested with ridge/logistic regression, a 3D CNN, a GNN, and a transformer, with scanner, protocol, and motion regressed out inside each training fold.

**Final cohort: n = 111. Results: see [RESULTS.md](RESULTS.md).**

## Data

**This repository contains no ADNI data**, because the ADNI Data Use Agreement does not allow it to be redistributed. `data/` and `outputs/` are git-ignored.

To reproduce the project:

1. Request access at [ida.loni.usc.edu](https://ida.loni.usc.edu).
2. Download the files below into `data/`.

| What | Put in |
|---|---|
| rsfMRI DICOMs (ADNI-2 `Resting State fMRI`, ADNI-3 `Axial rsfMRI (Eyes Open)`) | `data/raw/fmri/` |
| Image-collection metadata CSV, DXSUM, CDR | `data/tables/` |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The pipeline uses `dcm2niix` (installed by pip) and ANTsPy (`antspyx`). It needs no fMRIPrep, FreeSurfer, or Docker, and runs on a laptop at about 1 minute per subject. Run every command below from the repo root.

## How to run (in order)

```bash
# 1. Cohort: pick one rsfMRI scan per participant, balanced 40 CN / 40 MCI / 40 AD
python -m src.data.select_subjects --collection data/tables/<collection>.csv \
    --dxsum data/tables/DXSUM_*.csv --cdr data/tables/CDR_*.csv --n-per-group 40
python -m src.data.locate_scans                 # find each scan's DICOMs
python -m src.preprocessing.dicom_to_bids       # DICOM -> BIDS NIfTI

# 2. Preprocessing + ALFF/fALFF + Schaefer-200 regional time series
python -m src.preprocessing.light_preproc --out data/derivatives/alff_v2 --atlas_ts

# 3. 3D CNN on voxelwise ALFF (also defines the 5 outer CV folds every later step reuses)
python -m src.models.train --config configs/model_full117.yaml   # -> outputs/full117/

# 4. Regional features: ALFF per region + FC matrices (19,900 edges per subject)
python -m src.features.parcellate --maps_dir data/derivatives/alff_v2 --atlas schaefer200 --out data/derivatives/roi_v2_n111
python -m src.features.connectivity --out data/derivatives/roi_v2_n111

# 5. Motion exclusion (n = 117 -> 111) and the main analyses on n = 111
python -m src.models.fc_motion_exclusion --n_perm 100
bash scripts/run_n111.sh   # confound check + ridge/logistic, interpretability, transformer -> outputs/n111/
```

Steps 3 and 5 also have older or exploratory runs. These are listed in the table below (`scripts/run_roi_models*.sh`, `fc_pipeline_tests`, `fc_denoise_ablation`).

## What each file does

| File | What it does |
|---|---|
| **Data** | |
| `src/data/select_subjects.py` | Picks one rsfMRI scan per participant, with diagnosis and CDR-SB within 90 days, balanced by group and sex. Writes `cohort.csv`. |
| `src/data/locate_scans.py` | Finds each cohort scan's DICOM folder in the IDA download. Writes `scan_manifest.csv`. |
| **Preprocessing** | |
| `src/preprocessing/dicom_to_bids.py` | Converts DICOM to BIDS NIfTI with dcm2niix. |
| `src/preprocessing/light_preproc.py` | Main preprocessing, used in place of fMRIPrep: drops 5 volumes, does rigid motion correction and SyN registration to MNI at 3 mm, applies 6 mm smoothing, detrending, and 12 motion regressors, then computes ALFF/fALFF. `--atlas_ts` also saves Schaefer-200 time series. |
| `src/preprocessing/extract_confounds.py` | Saves uncleaned time series plus motion, FD, and aCompCor signals, for the denoising tests only. |
| **Features** | |
| `src/features/parcellate.py` | Averages ALFF/fALFF within atlas regions (Schaefer-200, AAL3). |
| `src/features/connectivity.py` | Band-passes the regional time series, computes Pearson correlation and Fisher z, and saves the 200×200 FC matrix per subject plus atlas and network info. |
| **Models** | |
| `src/models/dataset.py`, `cnn3d.py`, `train.py` | 3D CNN on voxelwise ALFF/fALFF: two heads (CDR-SB, CN/MCI/AD) and 5-fold CV. Configs are in `configs/`. |
| `src/models/baselines.py` | Ridge (CDR-SB) and logistic (diagnosis) regression on regional ALFF, with nested CV and permutation tests. |
| `src/models/confound_check.py` | Tests scanner vendor, protocol, and motion against diagnosis. Fits a confound-only baseline, then ridge/logistic on ALFF and FC with in-fold deconfounding (± age/sex). |
| `src/models/roi_models.py`, `train_roi.py` | Region-level deep models (GNN, transformer, painted 3D CNN), trained with the same folds, seeds, and deconfounding. `--features alff / alff_fc / fc_rows`, `--window` for time-window augmentation. |
| `src/models/fc_motion_exclusion.py` | Excludes subjects who would lose more than 50% of volumes to FD scrubbing (n = 111) and re-evaluates FC prediction. |
| `src/models/fc_pipeline_tests.py`, `fc_denoise_ablation.py` | Stricter denoising (24P, scrubbing, aCompCor) and tangent FC tests. All were worse than the original pipeline, so they were not used. |
| **Analysis** | |
| `src/analysis/interpret.py` | Haufe activation patterns, 7-network-pair summaries, and partial correlations with CDR-SB (FDR), plus figures. `--no_global` runs it without global-FC adjustment. |
| **Scripts** | |
| `scripts/run_n111.sh` | **Final analyses (n = 111):** confound check, interpretability, transformer variants. |
| `scripts/run_roi_models.sh`, `run_roi_models_deconf.sh` | Earlier n = 117 runs of all deep models, without and with deconfounding. |
| `scripts/run_transformer_v2.sh`, `resume_transformer_v2.sh` | Transformer v2 ablation at n = 117 (FC rows, window augmentation). |
| **Configs** | |
| `configs/paths.yaml`, `model*.yaml` | Data paths and CNN hyperparameters (`model_test15` is a 15-subject smoke test). |
