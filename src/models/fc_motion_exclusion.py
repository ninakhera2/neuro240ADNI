"""Original FC pipeline, re-evaluated after EXCLUDING high-motion subjects (instead of scrubbing volumes).

Exclusion rule: subjects who would lose > 50% of volumes under the scrubbing rule in fc_pipeline_tests.py
(FD > 0.5 mm, 1 volume before / 2 after, good segments < 5 volumes dropped) -> outputs/fc_tests/scrubbing.csv.
FC = original cleaning (alff_v2 ROI ts, 12 motion regressors, band-pass, Pearson -> Fisher z). Same outer folds,
in-fold deconfounding (scanner + protocol + mean FD [+ age, sex]) and ridge / logistic models as confound_check.py.

Reports: all 117 vs retained subjects (retrained), the 117-subject model's OOF predictions restricted to the
retained subjects (do the excluded subjects drive the result?), bootstrap 95% CIs, label-permutation p.

Usage (repo root):  python -m src.models.fc_motion_exclusion [--n_perm 100]
Outputs: outputs/fc_tests/exclusion_metrics.csv, excluded_subjects.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score

from src.models.baselines import metrics
from src.models.confound_check import load_confounds
from src.models.fc_pipeline_tests import load_ts, pearson_fc, run_cv


def boot_ci(y, s, task, rng, n=2000):
    f = (lambda yy, ss: roc_auc_score(yy == "AD", ss)) if task == "cn_ad" else (lambda yy, ss: pearsonr(yy, ss)[0])
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if task == "cn_ad" and len(set(y[i])) < 2:
            continue
        v.append(f(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_perm", type=int, default=100)
    ap.add_argument("--min_kept", type=float, default=50.0)
    a = ap.parse_args()
    out = Path("outputs/fc_tests")
    rng = np.random.default_rng(0)

    co = pd.read_csv("data/tables/cohort_final.csv").set_index("Subject")
    subjects = co.index.tolist()
    folds = pd.read_csv("outputs/full117/predictions.csv").set_index("Subject").fold.loc[subjects].to_numpy()
    sc = pd.read_csv(out / "scrubbing.csv").set_index("Subject").loc[subjects]
    keep = (sc.pct_kept >= a.min_kept).to_numpy()
    sc[~keep].join(co[["DX"]]).to_csv(out / "excluded_subjects.csv")
    print(f"excluded {(~keep).sum()}: {co.DX[~keep].value_counts().to_dict()}; retained {keep.sum()}: "
          f"{co.DX[keep].value_counts().to_dict()}", flush=True)

    conf, design = load_confounds(subjects)
    D = design.to_numpy()
    demo = np.column_stack([co.Age.values, (co.Sex == "F").astype(float).values])
    X = pearson_fc(load_ts(subjects, "original")[0])
    feats = {k: X for k in np.unique(folds)}
    deconf = {"deconf": (D, D.shape[1]), "deconf+agesex": (np.column_stack([D, demo]), D.shape[1] + 2)}
    print("mean FD: all %.3f, retained %.3f; FD-CDRSB rho retained %.2f" % (
        conf.mean_FD.mean(), conf.mean_FD[keep].mean(),
        pd.Series(conf.mean_FD[keep].values).corr(pd.Series(co.CDRSB[keep].values), method="spearman")))

    rows = []
    for task in ["cn_ad", "cdrsb", "dx3"]:
        y = (co.CDRSB if task == "cdrsb" else co.DX).values
        base = co.DX.isin(["CN", "AD"]).values if task == "cn_ad" else np.ones(len(co), bool)
        key = {"cdrsb": "r", "dx3": "bal_acc", "cn_ad": "auc"}[task]
        for dname, (extra, n_conf) in deconf.items():
            full_pred, full_score = run_cv(feats, y, folds, base, task, extra, n_conf)
            full_out = full_score if task == "cn_ad" else full_pred
            sub = keep[base]                                  # retained, within this task's subjects
            settings = {"all 117": (base, full_pred, full_out, None),
                        "all-117 model, scored on retained": (base & keep, full_pred[sub], full_out[sub], None),
                        "retained (retrained)": (base & keep,) + (None, None, None)}
            for setting, (sel, pred, sout, _) in settings.items():
                if pred is None:
                    pred, score = run_cv(feats, y, folds, sel, task, extra, n_conf)
                    sout = score if task == "cn_ad" else pred
                m = metrics(y[sel], pred, sout if task == "cn_ad" else None, task)
                lo = hi = p = np.nan
                if task != "dx3":
                    lo, hi = boot_ci(y[sel], sout.astype(float), task, rng)
                if a.n_perm and task != "dx3" and setting == "retained (retrained)":
                    null = []
                    for _ in range(a.n_perm):
                        yp = y.copy(); yp[sel] = rng.permutation(y[sel])
                        pp, sp = run_cv(feats, yp, folds, sel, task, extra, n_conf)
                        null.append(metrics(yp[sel], pp, sp, task)[key])
                    p = (1 + np.sum(np.array(null) >= m[key])) / (1 + a.n_perm)
                rows.append({"task": task, "deconf": dname, "setting": setting, "n": int(sel.sum()), key: m[key],
                             "ci_lo": lo, "ci_hi": hi, "perm_p": p})
                print(f"{task:6s} {dname:14s} {setting:36s} n={sel.sum():3d} {key} {m[key]:.3f}"
                      + (f" [{lo:.2f}, {hi:.2f}]" if lo == lo else "") + (f" perm p={p:.3f}" if p == p else ""),
                      flush=True)
    pd.DataFrame(rows).to_csv(out / "exclusion_metrics.csv", index=False)


if __name__ == "__main__":
    main()
