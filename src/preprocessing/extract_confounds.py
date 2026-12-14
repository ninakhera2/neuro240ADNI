"""Re-run motion correction + MNI registration and save UNCLEANED regional time series and nuisance signals,
so that different denoising strategies can be compared without re-running ANTs.

Same steps 1-3 as light_preproc.py (drop volumes, rigid moco, SyN to MNI on a 3 mm grid), then per subject saves:
  {Subject}_ts_raw.npy        (time, 200) Schaefer-200 means of the UNSMOOTHED warped data
  {Subject}_ts_smooth.npy     (time, 200) same after 6 mm smoothing (reproduces the original alff_v2 input)
  {Subject}_motion.npy        (time, 6)   rotations (rad) + translations (mm)
  {Subject}_fd.npy            (time,)     framewise displacement (ANTs)
  {Subject}_wm.npy, _csf.npy  (time, voxels-PCA) top 10 aCompCor components from MNI tissue masks
                              (ICBM152 2009 WM p>0.95 eroded once; CSF p>0.9), computed on detrended,
                              high-passed (0.01 Hz), variance-normalized voxel time series
  qc.csv                      TR, n_vols, FD summary, registration similarity, mask voxel counts

Usage (repo root):  python -m src.preprocessing.extract_confounds [--jobs 3]
Output: data/derivatives/fc_v3/
"""
import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.light_preproc import get_tr, motion_params, subject_id

warnings.filterwarnings("ignore")


def compcor(ts, tr, n=10):
    """ts (time, voxels) -> top-n principal component time series (aCompCor, Behzadi 2007)."""
    from nilearn.signal import clean
    x = clean(ts, detrend=True, standardize="zscore_sample", high_pass=0.01, t_r=tr)
    x = x[:, np.isfinite(x).all(0) & (x.std(0) > 0)]
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, :n] * s[:n], (s[:n] ** 2 / (s ** 2).sum())


def tissue_masks(ref_img):
    from nilearn import datasets, image
    from scipy import ndimage
    d = datasets.fetch_icbm152_2009(verbose=0)
    p = lambda k: image.resample_to_img(d[k], ref_img, interpolation="linear", force_resample=True,
                                        copy_header=True).get_fdata()
    wm = ndimage.binary_erosion(p("wm") > 0.95)
    csf = p("csf") > 0.9
    return wm, csf


def process(bold_path, out_dir, drop, fwhm):
    import tempfile
    import ants
    import nibabel as nib
    from nilearn import datasets, image, masking

    t0 = time.time()
    bold_path, out_dir = Path(bold_path), Path(out_dir)
    subj = subject_id(bold_path.parts[-3])
    js = json.loads(bold_path.with_suffix("").with_suffix(".json").read_text())

    with tempfile.TemporaryDirectory() as tmp:
        T = lambda name: str(Path(tmp) / name)
        img = image.index_img(nib.load(bold_path), slice(drop, None))
        n_vols = img.shape[3]
        tr, tr_note = get_tr(js, n_vols)
        img.to_filename(T("bold.nii.gz"))
        datasets.load_mni152_template(resolution=2).to_filename(T("tmpl.nii.gz"))

        a4d = ants.image_read(T("bold.nii.gz"))
        mc = ants.motion_correction(a4d, fixed=ants.get_average_of_timeseries(a4d), type_of_transform="BOLDRigid")
        moco, fd = mc["motion_corrected"], np.asarray(mc["FD"], dtype=float)
        params = motion_params(mc["motion_parameters"])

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
        w = nib.load(T("warped.nii.gz"))
        w = nib.Nifti1Image(np.asarray(w.dataobj, dtype=np.float32), w.affine, w.header)

    mni_mask = image.resample_to_img(datasets.load_mni152_brain_mask(resolution=2), w, interpolation="nearest",
                                     force_resample=True, copy_header=True)
    atl = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2, verbose=0).maps
    lab = masking.apply_mask(image.resample_to_img(atl, mni_mask, interpolation="nearest", force_resample=True,
                                                   copy_header=True), mni_mask).astype(int)

    def roi_means(ts):
        return np.stack([ts[:, lab == k].mean(axis=1) if (lab == k).any() else np.full(len(ts), np.nan)
                         for k in range(1, 201)], axis=1).astype(np.float32)

    raw = masking.apply_mask(w, mni_mask)                      # (time, voxels), unsmoothed
    np.save(out_dir / f"{subj}_ts_raw.npy", roi_means(raw))
    np.save(out_dir / f"{subj}_ts_smooth.npy", roi_means(masking.apply_mask(image.smooth_img(w, fwhm), mni_mask)))
    del raw

    data = np.asarray(w.dataobj)
    wm, csf = tissue_masks(w)
    brain = np.asarray(mni_mask.dataobj).astype(bool)
    wm, csf = wm & brain, csf & brain
    wm_pc, wm_var = compcor(data[wm].T, tr)
    csf_pc, csf_var = compcor(data[csf].T, tr)
    np.save(out_dir / f"{subj}_wm.npy", wm_pc.astype(np.float32))
    np.save(out_dir / f"{subj}_csf.npy", csf_pc.astype(np.float32))
    np.save(out_dir / f"{subj}_motion.npy", params.astype(np.float32))
    np.save(out_dir / f"{subj}_fd.npy", fd.astype(np.float32))

    return {"Subject": subj, "TR": tr, "n_vols": n_vols, "mean_FD": float(fd.mean()), "max_FD": float(fd.max()),
            "pct_FD_gt_0.5": float((fd > 0.5).mean() * 100), "reg_corr": sim, "wm_vox": int(wm.sum()),
            "csf_vox": int(csf.sum()), "wm_var5": float(wm_var[:5].sum()), "csf_var5": float(csf_var[:5].sum()),
            "motion_ok": params.shape == (n_vols, 6), "minutes": round((time.time() - t0) / 60, 1), "note": tr_note}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids", default="data/bids")
    ap.add_argument("--cohort", default="data/tables/cohort_final.csv")
    ap.add_argument("--out", default="data/derivatives/fc_v3")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--drop", type=int, default=5)
    ap.add_argument("--fwhm", type=float, default=6.0)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    keep = set(a.subjects or pd.read_csv(a.cohort).Subject)
    bolds = [b for b in sorted(Path(a.bids).glob("sub-*/func/*_task-rest_bold.nii.gz"))
             if subject_id(b.parts[-3]) in keep and not (out / f"{subject_id(b.parts[-3])}_fd.npy").exists()]
    print(f"{len(bolds)} subjects to process, {a.jobs} at a time", flush=True)

    per_job = str(max(1, (os.cpu_count() or 4) // a.jobs))
    for var in ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
        os.environ[var] = per_job

    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(process, str(b), str(out), a.drop, a.fwhm): b for b in bolds}
        for f in as_completed(futs):
            try:
                r = f.result(); rows.append(r)
                print(f"{r['Subject']}: {r['minutes']} min, meanFD {r['mean_FD']:.2f}, reg r={r['reg_corr']:.2f}, "
                      f"WM {r['wm_vox']} CSF {r['csf_vox']} vox", flush=True)
            except Exception as e:
                print(f"FAILED {futs[f].parts[-3]}: {e!r}", flush=True)
    if rows:
        qc_path = out / "qc.csv"
        new = pd.DataFrame(rows)
        if qc_path.exists():
            old = pd.read_csv(qc_path)
            new = pd.concat([old[~old.Subject.isin(new.Subject)], new])
        new.sort_values("Subject").to_csv(qc_path, index=False)


if __name__ == "__main__":
    main()
