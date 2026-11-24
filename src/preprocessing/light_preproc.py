"""Lightweight rsfMRI preprocessing + ALFF/fALFF. Laptop-friendly substitute for fMRIPrep.

Per subject (data/bids/sub-*/func/*_bold.nii.gz):
  1. drop first N volumes (T1 equilibration)
  2. rigid motion correction to the mean volume (ANTs)             -> framewise displacement
  3. brain mask (nilearn EPI mask), affine + SyN registration of the
     mean EPI to MNI152, applied to every volume, output on a 3 mm grid
  4. 6 mm smoothing, linear detrend, regress 6 motion params + derivatives
  5. ALFF (mean amplitude 0.01-0.08 Hz) and fALFF (band / full-spectrum amplitude)

No T1 / FreeSurfer / Docker needed. Writes only the small maps by default:
  data/derivatives/alff/{Subject}_alff.nii.gz, {Subject}_falff.nii.gz
  data/derivatives/alff/qc.csv  (TR, volumes, mean/max FD, registration similarity)
With --atlas_ts, also saves Schaefer-200 regional time series (cleaned, unfiltered) for connectivity:
  {Subject}_schaefer200_ts.npy   (time, 200)

Usage (repo root):
    python -m src.preprocessing.light_preproc                 # all subjects not yet done
    python -m src.preprocessing.light_preproc --subjects 123_S_4567 --jobs 1
"""
import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ADNI_TR = 3.0  # ADNI-2/3 rsfMRI protocol TR; used when the header TR is implausible


def subject_id(bids_label: str) -> str:
    s = bids_label.replace("sub-", "")      # 123S4567 -> 123_S_4567
    return f"{s[:3]}_S_{s[4:]}"


def get_tr(js: dict, n_vols: int) -> tuple[float, str]:
    tr = float(js.get("RepetitionTime", 0) or 0)
    if 1.5 <= tr <= 3.5:
        return tr, ""
    return ADNI_TR, f"header TR {tr} implausible for {n_vols} vols, using {ADNI_TR}"


def motion_params(transforms) -> np.ndarray:
    """ANTs per-volume rigid transforms -> (time, 6): 3 rotations (rad) + 3 translations (mm)."""
    import ants
    from scipy.spatial.transform import Rotation

    rows = []
    for t in transforms:
        f = t[0] if isinstance(t, (list, tuple)) else t
        p = np.asarray(ants.read_transform(f).parameters, dtype=float)
        rot = Rotation.from_matrix(p[:9].reshape(3, 3)).as_euler("xyz") if p.size >= 12 else p[:3]
        rows.append(np.concatenate([rot, p[-3:]]))
    return np.vstack(rows)


def alff_falff(ts: np.ndarray, tr: float, band=(0.01, 0.08)):
    """ts: (voxels, time). Returns ALFF and fALFF per voxel."""
    n = ts.shape[1]
    freqs = np.fft.rfftfreq(n, d=tr)
    amp = np.abs(np.fft.rfft(ts, axis=1)) * 2 / n
    inband = (freqs >= band[0]) & (freqs <= band[1])
    full = freqs > 0
    alff = amp[:, inband].mean(axis=1)
    falff = amp[:, inband].sum(axis=1) / np.maximum(amp[:, full].sum(axis=1), 1e-12)
    return alff, falff


def process(bold_path: str, out_dir: str, drop: int, fwhm: float, atlas_ts: bool = False) -> dict:
    import tempfile
    import ants
    import nibabel as nib
    from nilearn import datasets, image, masking, signal

    t0 = time.time()
    bold_path, out_dir = Path(bold_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    subj = subject_id(bold_path.parts[-3])
    js = json.loads(bold_path.with_suffix("").with_suffix(".json").read_text())

    with tempfile.TemporaryDirectory() as tmp:
        T = lambda name: str(Path(tmp) / name)
        img = image.index_img(nib.load(bold_path), slice(drop, None))
        n_vols = img.shape[3]
        tr, tr_note = get_tr(js, n_vols)
        img.to_filename(T("bold.nii.gz"))
        datasets.load_mni152_template(resolution=2).to_filename(T("tmpl.nii.gz"))

        # 1) motion correction (rigid, to mean)
        a4d = ants.image_read(T("bold.nii.gz"))
        mc = ants.motion_correction(a4d, fixed=ants.get_average_of_timeseries(a4d), type_of_transform="BOLDRigid")
        moco, fd = mc["motion_corrected"], np.asarray(mc["FD"], dtype=float)
        params = motion_params(mc["motion_parameters"])

        # 2) brain-masked mean EPI -> MNI152 2 mm (affine + SyN), apply to all volumes on a 3 mm grid
        mean_epi = ants.get_average_of_timeseries(moco)
        ants.image_write(mean_epi, T("mean.nii.gz"))
        masking.compute_epi_mask(T("mean.nii.gz")).to_filename(T("mask.nii.gz"))
        mean_brain = mean_epi * ants.image_read(T("mask.nii.gz"))
        tmpl = ants.image_read(T("tmpl.nii.gz"))
        reg = ants.registration(fixed=tmpl, moving=mean_brain, type_of_transform="SyN")
        sim = abs(float(ants.image_similarity(tmpl, reg["warpedmovout"], metric_type="Correlation")))
        tmpl3 = ants.resample_image(tmpl, (3, 3, 3), use_voxels=False, interp_type=0)
        warped = ants.apply_transforms(fixed=tmpl3, moving=moco, transformlist=reg["fwdtransforms"], imagetype=3)
        ants.image_write(warped, T("warped.nii.gz"))
        ants.image_write(reg["warpedmovout"], str(out_dir / f"{subj}_meanEPI_MNI2mm.nii.gz"))  # for visual QC

        # 3) smooth, clean, ALFF
        w_nib = image.smooth_img(nib.load(T("warped.nii.gz")), fwhm)
        mni_mask = image.resample_to_img(datasets.load_mni152_brain_mask(resolution=2), w_nib, interpolation="nearest")
        ts = masking.apply_mask(w_nib, mni_mask)                       # (time, voxels)

    conf = None
    if params.ndim == 2 and params.shape[0] == n_vols:
        p = params[:, -6:]
        conf = np.hstack([p, np.vstack([np.zeros((1, p.shape[1])), np.diff(p, axis=0)])])
    ts = signal.clean(ts, detrend=True, standardize=False, confounds=conf, t_r=tr)
    alff, falff = alff_falff(ts.T, tr)
    if atlas_ts:
        atl = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2, verbose=0).maps
        lab = masking.apply_mask(image.resample_to_img(atl, mni_mask, interpolation="nearest"), mni_mask).astype(int)
        roi_ts = np.stack([ts[:, lab == k].mean(axis=1) if (lab == k).any() else np.full(len(ts), np.nan)
                           for k in range(1, 201)], axis=1)
        np.save(out_dir / f"{subj}_schaefer200_ts.npy", roi_ts.astype(np.float32))
    for name, v in [("alff", alff), ("falff", falff)]:
        masking.unmask(v.astype(np.float32), mni_mask).to_filename(out_dir / f"{subj}_{name}.nii.gz")

    return {"Subject": subj, "TR": tr, "n_vols": n_vols, "mean_FD": float(fd.mean()), "max_FD": float(fd.max()),
            "pct_FD_gt_0.5": float((fd > 0.5).mean() * 100), "reg_corr": sim, "confounds": conf is not None,
            "minutes": round((time.time() - t0) / 60, 1), "note": tr_note}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids", default="data/bids")
    ap.add_argument("--out", default="data/derivatives/alff")
    ap.add_argument("--subjects", nargs="*", help="e.g. 123_S_4567 (default: all)")
    ap.add_argument("--drop", type=int, default=5, help="initial volumes to discard")
    ap.add_argument("--fwhm", type=float, default=6.0)
    ap.add_argument("--jobs", type=int, default=3, help="subjects in parallel (each uses ~3-4 GB RAM)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--atlas_ts", action="store_true", help="also save Schaefer-200 regional time series")
    a = ap.parse_args()

    out = Path(a.out)
    bolds = sorted(Path(a.bids).glob("sub-*/func/*_task-rest_bold.nii.gz"))
    if a.subjects:
        bolds = [b for b in bolds if subject_id(b.parts[-3]) in set(a.subjects)]
    if not a.redo:
        bolds = [b for b in bolds if not (out / f"{subject_id(b.parts[-3])}_falff.nii.gz").exists()]
    print(f"{len(bolds)} subjects to process, {a.jobs} at a time")

    # Split cores across workers; otherwise every worker's ANTs/BLAS grabs all cores and the machine thrashes.
    import os
    per_job = str(max(1, (os.cpu_count() or 4) // a.jobs))
    for var in ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
        os.environ[var] = per_job

    qc_path = out / "qc.csv"
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(process, str(b), str(out), a.drop, a.fwhm, a.atlas_ts): b for b in bolds}
        for f in as_completed(futs):
            try:
                r = f.result(); rows.append(r)
                print(f"{r['Subject']}: {r['minutes']} min, meanFD {r['mean_FD']:.2f}, reg r={r['reg_corr']:.2f} {r['note']}")
            except Exception as e:
                print(f"FAILED {futs[f].parts[-3]}: {e!r}")
    if rows:
        new = pd.DataFrame(rows)
        if qc_path.exists():
            old = pd.read_csv(qc_path)
            new = pd.concat([old[~old.Subject.isin(new.Subject)], new])
        new.sort_values("Subject").to_csv(qc_path, index=False)
        print(f"QC: {qc_path}")


if __name__ == "__main__":
    main()
