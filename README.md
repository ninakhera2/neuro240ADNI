# NEURO240: Predicting Alzheimer's Disease Severity from Resting-State fMRI

Course project (educational use only). A 3D CNN trained on voxelwise ALFF maps from ADNI-2/3 resting-state fMRI to predict **CDR-SB** (regression, evaluated by MSE), with secondary **CN / MCI / AD** classification. Compared against a ridge/logistic baseline on region-level features.

**Results so far: see [RESULTS.md](RESULTS.md).**

## Data

**This repository contains no ADNI data.** ADNI data cannot be redistributed under the ADNI Data Use Agreement. To reproduce the project, request access at [ida.loni.usc.edu](https://ida.loni.usc.edu) and download the following into `data/` (which is git-ignored):

| What | IDA location | Put in |
|---|---|---|
| rsfMRI (ADNI-2 `Resting State fMRI`, ADNI-3 `Axial rsfMRI (Eyes Open)`), DICOM | Image Collections | `data/raw/fmri/` |
| T1 (ADNI-2 `MPRAGE`/`IR-SPGR`, ADNI-3 `Accelerated Sagittal MPRAGE`), DICOM | Image Collections | `data/raw/t1/` |
| Collection metadata CSVs | Image Collections → CSV | `data/tables/` |
| ADNIMERGE, DXSUM, CDR, PTDEMOG, MRI QC | Study Data | `data/tables/` |

## Pipeline

1. **DICOM → BIDS**: `dcm2bids` / `heudiconv` → `data/bids/`
2. **Preprocessing**: fMRIPrep (motion correction, T1 coregistration, MNI152 normalization) → `data/derivatives/fmriprep/`
3. **Features**: ALFF / fALFF maps (nilearn) → `data/derivatives/alff/`
4. **Labels**: match scans to clinical visits by `RID` + scan date ≈ `EXAMDATE` (±90 days); CDR-SB target, DX for binned classes
5. **Splits**: train / val / test **by participant (RID)**, never by scan, to prevent leakage
6. **Models**: 3D CNN (`src/models/`) vs. ridge/logistic regression on atlas-parcellated features

## Layout

```
src/
  data/           # table loading, scan-visit matching, participant splits
  preprocessing/  # BIDS conversion, fMRIPrep job scripts
  features/       # ALFF/fALFF, atlas parcellation
  models/         # 3D CNN, baselines, training/eval
notebooks/        # exploration
configs/          # paths & hyperparameters
data/             # LOCAL ONLY, git-ignored
```
