"""Step-by-step ablation of the T1 denoising pipeline (fc_pipeline_tests.py): which step costs predictive signal?

All variants: Schaefer-200 Pearson FC (Fisher z), detrend + band-pass 0.01-0.08 Hz + confound regression in one
nilearn.signal.clean call, same deconfounded ridge/logistic protocol and folds as fc_pipeline_tests.py.

  S1 smooth, 12P            original cleaning but with simultaneous filtering (isolates filter order)
  U1 unsmoothed, 12P        isolates smoothing
  U2 unsmoothed, 24P
  U3 unsmoothed, 24P+scrub
  U4 unsmoothed, 24P+scrub+aCompCor 5+5     (= T1)
  U5 unsmoothed, 24P+aCompCor 5+5 (no scrub)
  U6 unsmoothed, 24P+scrub+aCompCor 2+2
  S4 smooth, 24P+scrub+aCompCor 5+5

Usage (repo root):  python -m src.models.fc_denoise_ablation
Outputs: outputs/fc_tests/ablation_metrics.csv, ablation_quality.csv, ablation_bootstrap.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from nilearn.signal import clean
from scipy.stats import spearmanr

from src.models.baselines import metrics
from src.models.confound_check import load_confounds
from src.models.fc_pipeline_tests import (BAND, IU, boot_diff, fingerprint, friston24, halves, load_ts, partial_r,
                                          pearson_fc, run_cv, scrub_mask)

V3 = Path("data/derivatives/fc_v3")
VARIANTS = {  # name: (ts file, motion model, scrub, n aCompCor per tissue)
    "S1 smooth 12P": ("smooth", 12, False, 0),
    "U1 unsmoothed 12P": ("raw", 12, False, 0),
    "U2 unsmoothed 24P": ("raw", 24, False, 0),
    "U3 +scrub": ("raw", 24, True, 0),
    "U4 +scrub +aCompCor5 (=T1)": ("raw", 24, True, 5),
    "U5 24P +aCompCor5, no scrub": ("raw", 24, False, 5),
    "U6 +scrub +aCompCor2": ("raw", 24, True, 2),
    "S4 smooth +scrub +aCompCor5": ("smooth", 24, True, 5),
}


def variant_ts(subjects, ts_kind, motion, scrub, ncc):
    tr = pd.read_csv(V3 / "qc.csv").set_index("Subject").TR
    out = []
    for s in subjects:
        x = np.load(V3 / f"{s}_ts_{ts_kind}.npy").astype(float)
        p = np.load(V3 / f"{s}_motion.npy").astype(float)
        conf = friston24(p) if motion == 24 else friston24(p)[:, :12]
        if ncc:
            conf = np.hstack([conf, np.load(V3 / f"{s}_wm.npy")[:, :ncc], np.load(V3 / f"{s}_csf.npy")[:, :ncc]])
        keep = scrub_mask(np.load(V3 / f"{s}_fd.npy").astype(float)) if scrub else None
        out.append(clean(x, detrend=True, standardize="zscore_sample", confounds=conf, sample_mask=keep,
                         t_r=float(tr[s]), **BAND))
    return out


def main():
    out = Path("outputs/fc_tests")
    rng = np.random.default_rng(0)
    co = pd.read_csv("data/tables/cohort_final.csv").set_index("Subject")
    subjects = co.index.tolist()
    folds = pd.read_csv("outputs/full117/predictions.csv").set_index("Subject").fold.loc[subjects].to_numpy()
    conf, design = load_confounds(subjects)
    D = design.to_numpy()
    demo = np.column_stack([co.Age.values, (co.Sex == "F").astype(float).values])
    info = pd.read_csv("data/derivatives/roi_v2/schaefer200_info.csv")
    xyz = info[["x", "y", "z"]].to_numpy()
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)[IU]
    fd = conf.mean_FD.to_numpy()
    qc_cov = np.column_stack([demo, D[:, :-1]])

    ts = {"original": load_ts(subjects, "original")[0]}
    ts.update({k: variant_ts(subjects, *v) for k, v in VARIANTS.items()})

    tasks = {"cdrsb": np.ones(len(co), bool), "cn_ad": co.DX.isin(["CN", "AD"]).values}
    deconf = {"deconf": (D, D.shape[1]), "deconf+agesex": (np.column_stack([D, demo]), D.shape[1] + 2)}
    qrows, rows, brows, oof = [], [], [], {}
    for name, t in ts.items():
        X = pearson_fc(t)
        r, p = partial_r(X, fd, qc_cov)
        acc, w, b = fingerprint(*map(pearson_fc, halves(t)))
        q = {"condition": name, "mean_fc": X.mean(), "qcfc_pct_p05": 100 * (p < 0.05).mean(),
             "qcfc_median_abs_r": np.median(np.abs(r)), "qcfc_distance_rho": spearmanr(r, dist)[0],
             "within_minus_between": w - b}
        res = {}
        feats = {k: X for k in np.unique(folds)}
        for task, sel in tasks.items():
            y = (co.CDRSB if task == "cdrsb" else co.DX).values
            key = "r" if task == "cdrsb" else "auc"
            for dname, (extra, n_conf) in deconf.items():
                pred, score = run_cv(feats, y, folds, sel, task, extra, n_conf)
                m = metrics(y[sel], pred, score, task)
                oof[(task, dname, name)] = (score if task == "cn_ad" else pred).astype(float)
                rows.append({"task": task, "deconf": dname, "condition": name, key: m[key]})
                res[f"{task}|{dname}"] = m[key]
                if name != "original":
                    obs, lo, hi, p1 = boot_diff(y[sel], oof[(task, dname, "original")], oof[(task, dname, name)],
                                                task, 2000, rng)
                    brows.append({"task": task, "deconf": dname, "condition": name, "metric": key,
                                  "diff_vs_original": obs, "ci_lo": lo, "ci_hi": hi, "p_one_sided": p1})
        qrows.append(q)
        print(f"{name:30s} meanFC {q['mean_fc']:.3f} QC-FC% {q['qcfc_pct_p05']:5.1f} dist {q['qcfc_distance_rho']:+.2f} "
              f"w-b {w - b:.3f} | AUC {res['cn_ad|deconf']:.3f}/{res['cn_ad|deconf+agesex']:.3f}  "
              f"r {res['cdrsb|deconf']:.3f}/{res['cdrsb|deconf+agesex']:.3f}", flush=True)
    pd.DataFrame(qrows).to_csv(out / "ablation_quality.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "ablation_metrics.csv", index=False)
    pd.DataFrame(brows).to_csv(out / "ablation_bootstrap.csv", index=False)


if __name__ == "__main__":
    main()
