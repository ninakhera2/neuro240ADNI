# Results log

All numbers are out-of-fold, on the same 5 outer folds (the voxel CNN's, `outputs/full117/predictions.csv`).
"Deconf." = every feature residualized on scanner maker + acquisition protocol + mean FD, fit on the training
fold only; "+ age/sex" adds age and sex to the residualization. Tasks: CDR-SB (ridge, Pearson r), CN vs AD
(logistic, ROC AUC), CN/MCI/AD (multinomial logistic, balanced accuracy, chance 0.33). Brackets = bootstrap 95% CI.
No ADNI data or subject identifiers are stored in this repository.

## Current cohort: n = 111 (39 CN / 37 MCI / 35 AD) — as of 2026-12-04

Started from 120 subjects. Excluded: 1 corrupt DICOM series, 2 with mean FD > 0.5 mm (n = 117), then 6
high-motion subjects (3 AD, 2 MCI, 1 CN) who would lose > 50% of volumes under scrubbing
(FD > 0.5 mm, 1 volume before / 2 after, good segments < 5 volumes dropped). Reasons per subject in
`data/tables/exclusions.csv` (local only).

### Main result: FC on n = 111 (`src/models/fc_motion_exclusion.py`)

Schaefer-200 Pearson FC (Fisher z), original cleaning (12 motion regressors, 0.01–0.08 Hz band-pass).

| Target | Deconf. | Deconf. + age/sex |
|---|---|---|
| CN vs AD AUC | **.822** [.71, .91], perm p = .01 | **.778** [.67, .88], perm p = .01 |
| CDR-SB r | **.395** [.27, .52], perm p = .01 | **.330** [.20, .46], perm p = .01 |
| CN/MCI/AD bal. acc. | .409 | .399 |

Permutation p from 100 label permutations of the full outer CV (.01 is the floor). On the same 111 subjects,
the n = 117 model's predictions give AUC .775 / r .324 (deconf. + age/sex), so the excluded subjects were adding
noise rather than driving the result. Mean FD still correlates weakly with CDR-SB in the retained cohort
(Spearman ρ = .17; .19 at n = 117).

### Re-runs on n = 111

`scripts/run_n111.sh` → `outputs/n111/`. Same folds and settings as n = 117; FC/ALFF read from
`data/derivatives/roi_v2_n111` (subset to the cohort, in cohort order).

**Confound check** (`outputs/n111/confound_check/`)

| Features | CN vs AD AUC | CDR-SB r | CN/MCI/AD bal. acc. |
|---|---|---|---|
| Scanner + protocol + FD only | .687 | .193 | .472 |
| Age + sex + confounds | .698 | .279 | .479 |
| FC, not deconfounded | .927 | .525 | .453 |
| ALFF, deconf. | .398 | .052 | .290 |
| FC, deconf. | .822 (p = .01) | .395 (p = .01) | .409 (p = .10) |
| FC, deconf. + age/sex | .778 (p = .01) | .330 (p = .01) | .399 (p = .06) |

Scanner maker is still decodable from the features (balanced acc. ALFF .83, FC .72; chance .33), so the
un-deconfounded FC numbers are inflated. ALFF carries no signal once scanner is removed. Three-class diagnosis is
not significant.

**Interpretability** (`outputs/n111/interpret/`, figures in `outputs/n111/figures/`; relative FC, controlling
scanner, protocol, FD, age, sex and global FC; FDR over 28 network pairs). CDR-SB and CN-vs-AD patterns agree
(r = .91). The n = 117 findings replicate:

| Network pair | Partial r with CDR-SB | q | AD vs CN t | q |
|---|---|---|---|---|
| Control–Default | **+.447** | < .001 | +4.54 | .001 |
| Visual–Somatomotor | **−.332** | .009 | −2.78 | .049 |
| Within Control | **+.287** | .031 | +2.29 | .079 |
| Within Somatomotor | −.246 | .057 | −3.03 | .032 |
| Somatomotor–Salience/Ventral attention | −.214 | .094 | −3.23 | .027 |
| Salience–Default, within Default | +.26, +.25 | .057 | +2.50, +2.64 | .06 |

Same picture as before, slightly sharper: association networks (Control, Default) more coupled with severity,
sensory/attention networks (Visual, Somatomotor, Salience) less. Top regions are mostly medial/dorsal prefrontal
and parietal Default regions plus right somatomotor cortex.

**Transformer v2** (deconf. + age/sex; `outputs/n111/deep/`)

| Variant | CN vs AD AUC | CDR-SB r | CN/MCI/AD bal. acc. |
|---|---|---|---|
| A: full FC rows | .774 | .375 | .446 |
| B: network-summary FC + time-window augmentation | .639 | .202 | .382 |
| C: full FC rows + time-window augmentation | **.836** | **.400** | .436 |
| Logistic / ridge on FC (for reference) | .778 | .330 | .399 |

The full-FC-row transformer is about as good as the linear model (A) or numerically better (C). At n = 117,
A was best (.805) and C slightly lower (.78), so the A-vs-C ordering is within run-to-run noise. No paired test
vs the linear model has been run at n = 111; at n = 117 the difference was not significant.

## Denoising and tangent-space FC (n = 117, 2026-12-04)

Question: does stronger motion denoising and/or tangent-space FC give cleaner FC and better prediction?

- `src/preprocessing/extract_confounds.py` re-runs motion correction + MNI registration and saves uncleaned
  regional time series (smoothed and unsmoothed), motion parameters, FD, and aCompCor components (ICBM152 2009
  WM p > .95 eroded once, CSF p > .9). Re-running registration does not change FC (per-subject edge r .96–.99
  with the original; prediction within ±.02).
- `src/models/fc_pipeline_tests.py`: T1 = unsmoothed, 24 motion parameters + aCompCor (5 WM + 5 CSF) + scrubbing,
  regression and band-pass in one `nilearn.signal.clean` call; T2 = original cleaning + tangent-space FC
  (Ledoit–Wolf, reference refit on each training fold); T3 = T1 + T2.

**FC quality** (label-free). QC-FC = partial correlation of each edge with mean FD (controlling age, sex, scanner,
protocol). Fingerprint = similarity of FC from the first vs second half of the scan.

| | QC-FC % edges p < .05 | Median \|r\| | Distance dependence ρ | Within − between subject |
|---|---|---|---|---|
| Original | 15.9 | .089 | −.29 | .37 |
| T1 denoising | 26.4 | .117 | −.13 | .44 |
| T2 tangent | 8.2 | .073 | −.22 | .36 |
| T3 both | **6.0** | **.066** | **+.03** | **.64** |

**Prediction** (deconf. + age/sex; Δ = paired bootstrap vs original)

| | CN vs AD AUC | Δ [95% CI] | CDR-SB r | Δ [95% CI] |
|---|---|---|---|---|
| Original | .742 | | .309 | |
| T1 denoising | .542 | −.20 [−.37, −.04] | .228 | −.08 [−.26, +.08] |
| T2 tangent | .609 | −.13 [−.26, −.01] | .205 | −.10 [−.29, +.08] |
| T3 both | .566 | −.18 [−.34, −.01] | .075 | −.23 [−.44, −.02] |

**Step-by-step ablation** (`src/models/fc_denoise_ablation.py`, Pearson FC, deconf. + age/sex)

| Step | AUC | r |
|---|---|---|
| Original | .742 | .309 |
| Single-step filtering + regression (smoothed, 12P) | .762 | .301 |
| + unsmoothed | .757 | .302 |
| + 24 motion parameters | .682 | .209 |
| + scrubbing | .638 | .157 |
| + aCompCor 5 + 5 (= T1) | .542 | .228 |
| 24P + aCompCor, no scrubbing | .566 | .189 |
| 24P + scrubbing + aCompCor 2 + 2 | .484 | .115 |
| Smoothed, 24P + scrubbing + aCompCor 5 + 5 | .534 | .223 |

Interpretation: smoothing and filter order do not matter; predictive signal shrinks with each motion-targeted
step. AD subjects have more high-motion volumes (median 1.8% of volumes with FD > 0.5 mm vs 0.5% in CN/MCI),
so part of the variance these steps remove tracks diagnosis. It cannot be separated here whether that variance is
artifact or motion-correlated neural signal. Tangent-space FC did not help at this sample size (~93 training
subjects per fold). Decision: keep the original cleaning and exclude high-motion subjects instead of scrubbing.

## Earlier results (n = 117)

- **Voxel 3D CNN on ALFF**: chance (DX bal. acc. .39, CDR-SB r .12), no better than age + sex.
- **Scanner confound**: scanner maker tracks diagnosis (Siemens mostly CN, Philips mostly AD). Scanner + protocol
  + FD alone: CN vs AD AUC .72, CDR-SB r .20. Region ALFF after in-fold deconfounding: nothing (r .01).
- **FC ridge/logistic, deconf. + age/sex**: AUC .74, r .31 (perm p = .01); deconf. only AUC .79, r .37.
  Within-vendor CN vs AD AUC .76–.92.
- **Deep models, deconf. + age/sex**: transformer with full FC rows as tokens AUC .805 [.70, .90], r .40
  (vs logistic: ΔAUC +.06 [−.03, +.16], Δr +.09 [−.03, +.20], not significant); time-window augmentation adds
  nothing; GNN / painted CNN / transformer with network-summary FC ≤ AUC .64.
- **Interpretability** (Haufe patterns, network-pair partial correlations, FDR; relative FC after removing
  global mean FC, which alone predicts nothing): Control–Default FC increases with severity (partial r .43,
  q < .001; AD > CN t = 4.4, q = .001), within-Control increases (q = .025), Visual–Somatomotor decreases
  (r −.32, q = .009). Association networks become more coupled, sensory networks less.
