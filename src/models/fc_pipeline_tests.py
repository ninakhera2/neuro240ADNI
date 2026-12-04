"""Does better motion denoising and/or tangent-space FC improve FC-based prediction and FC data quality?

Conditions (all Schaefer-200, all evaluated identically):
  original        current FC: smoothed ROI ts (alff_v2), 12 motion regressors, then band-pass, Pearson -> Fisher z
  original_rerun  same cleaning on the re-run registration (data/derivatives/fc_v3/*_ts_smooth.npy): sanity check
  T1 preproc      unsmoothed ROI ts; 24 motion params (6 + derivatives + squares) + aCompCor (5 WM + 5 CSF);
                  scrubbing (FD > 0.5 mm, 1 vol before / 2 after, good segments < 5 vols dropped);
                  detrend + band-pass (0.01-0.08 Hz) + regression in one nilearn.signal.clean call; Pearson -> z
  T2 tangent      original cleaning, tangent-space FC (Ledoit-Wolf covariances, reference = geometric mean of
                  the TRAINING subjects of each outer fold; refit per fold, so no test information leaks)
  T3 both         T1 cleaning + T2 tangent FC

Prediction: same protocol as confound_check.py -- the CNN's 5 outer folds; every edge residualized on scanner
maker + protocol + mean FD [+ age, sex] within the training fold; RidgeCV (CDR-SB) / LogisticRegressionCV
(CN vs AD, CN/MCI/AD). Optional label-permutation p (--n_perm) and paired bootstrap vs `original` (--n_boot).

Data quality (label-free, full sample):
  QC-FC        per-edge partial correlation of FC with mean FD (controlling age, sex, scanner, protocol):
               % edges p < .05, median |r|, and distance dependence (Spearman of QC-FC r with ROI distance)
  fingerprint  FC from the 1st vs 2nd half of each scan: identification accuracy and
               within- minus between-subject similarity (higher = more subject-specific signal, less noise)

Usage (repo root):  python -m src.models.fc_pipeline_tests [--n_perm 100] [--n_boot 2000]
Outputs: outputs/fc_tests/ metrics.csv, bootstrap.csv, quality.csv, scrubbing.csv, predictions.csv
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from nilearn.connectome import ConnectivityMeasure
from nilearn.signal import clean
from scipy.stats import pearsonr, spearmanr, t as t_dist
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from src.models.baselines import metrics
from src.models.confound_check import load_confounds, model_for

warnings.filterwarnings("ignore")
IU = np.triu_indices(200, 1)
BAND = dict(low_pass=0.08, high_pass=0.01)


# ---------------------------------------------------------------- time series under each cleaning strategy
def scrub_mask(fd, thr=0.5, before=1, after=2, min_seg=5):
    bad = fd > thr
    out = bad.copy()
    for i in np.flatnonzero(bad):
        out[max(0, i - before):i + after + 1] = True
    good = ~out
    i = 0                                       # drop good segments shorter than min_seg
    while i < len(good):
        if good[i]:
            j = i
            while j < len(good) and good[j]:
                j += 1
            if j - i < min_seg:
                good[i:j] = False
            i = j
        else:
            i += 1
    return good


def friston24(p):
    d = np.vstack([np.zeros((1, 6)), np.diff(p, axis=0)])
    return np.hstack([p, d, p ** 2, d ** 2])


def load_ts(subjects, strategy, v2="data/derivatives/alff_v2", v3="data/derivatives/fc_v3"):
    """Returns list of cleaned, z-scored (time, 200) arrays and a scrubbing summary DataFrame."""
    tr = pd.read_csv(Path(v3 if strategy != "original" else v2) / "qc.csv").set_index("Subject").TR
    out, scrub = [], []
    for s in subjects:
        t_r = float(tr[s])
        if strategy == "original":
            x = np.load(Path(v2) / f"{s}_schaefer200_ts.npy").astype(float)
            x = clean(x, detrend=True, standardize="zscore_sample", t_r=t_r, **BAND)
        elif strategy == "original_rerun":
            x = np.load(Path(v3) / f"{s}_ts_smooth.npy").astype(float)
            p = np.load(Path(v3) / f"{s}_motion.npy").astype(float)
            c12 = np.hstack([p, np.vstack([np.zeros((1, 6)), np.diff(p, axis=0)])])
            x = clean(x, detrend=True, standardize=False, confounds=c12, t_r=t_r)
            x = clean(x, detrend=True, standardize="zscore_sample", t_r=t_r, **BAND)
        elif strategy == "preproc":
            x = np.load(Path(v3) / f"{s}_ts_raw.npy").astype(float)
            p = np.load(Path(v3) / f"{s}_motion.npy").astype(float)
            fd = np.load(Path(v3) / f"{s}_fd.npy").astype(float)
            conf = np.hstack([friston24(p), np.load(Path(v3) / f"{s}_wm.npy")[:, :5],
                              np.load(Path(v3) / f"{s}_csf.npy")[:, :5]])
            keep = scrub_mask(fd)
            x = clean(x, detrend=True, standardize="zscore_sample", confounds=conf, sample_mask=keep,
                      t_r=t_r, **BAND)
            scrub.append({"Subject": s, "n_vols": len(fd), "kept": int(keep.sum()), "pct_kept": 100 * keep.mean()})
        else:
            raise ValueError(strategy)
        if not np.isfinite(x).all():
            raise ValueError(f"{s} {strategy}: non-finite time series")
        out.append(x)
    return out, pd.DataFrame(scrub)


def pearson_fc(ts_list):
    return np.stack([np.arctanh(np.clip(np.corrcoef(x.T), -0.999, 0.999))[IU] for x in ts_list])


def tangent_fc(train_ts, all_ts):
    cm = ConnectivityMeasure(cov_estimator=LedoitWolf(store_precision=False), kind="tangent",
                             vectorize=False, standardize=False)
    cm.fit(train_ts)
    return np.stack([m[IU] for m in cm.transform(all_ts)])


# ---------------------------------------------------------------- prediction
def run_cv(feats, y, folds, sel, task, extra, n_conf):
    """feats: dict fold -> (N_all, edges) features for that fold (tangent refit per fold)."""
    yy = y[sel]
    f = folds[sel]
    pred = np.empty(len(yy), dtype=float if task == "cdrsb" else object)
    score = np.full(len(yy), np.nan)
    for k in np.unique(f):
        X = np.column_stack([feats[k][sel], extra[sel]]) if n_conf else feats[k][sel]
        tr, te = f != k, f == k
        m = model_for(task, n_conf).fit(X[tr], yy[tr])
        pred[te] = m.predict(X[te])
        if task == "cn_ad":
            score[te] = m.predict_proba(X[te])[:, list(m.classes_).index("AD")]
    return pred, score


def boot_diff(y, a, b, task, n_boot, rng):
    """Paired bootstrap of metric(b) - metric(a); a/b are OOF scores (AUC) or predictions (r)."""
    f = (lambda yy, s: roc_auc_score(yy == "AD", s)) if task == "cn_ad" else (lambda yy, s: pearsonr(yy, s)[0])
    obs = f(y, b) - f(y, a)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if task == "cn_ad" and len(set(y[i])) < 2:
            continue
        d.append(f(y[i], b[i]) - f(y[i], a[i]))
    d = np.array(d)
    return obs, np.percentile(d, 2.5), np.percentile(d, 97.5), (d <= 0).mean()


# ---------------------------------------------------------------- data quality
def partial_r(X, v, C):
    """Partial correlation of every column of X with v, controlling C (with intercept)."""
    C1 = np.column_stack([np.ones(len(v)), C])
    res = lambda A: A - C1 @ np.linalg.lstsq(C1, A, rcond=None)[0]
    Xr, vr = res(X), res(v[:, None])[:, 0]
    Xr = (Xr - Xr.mean(0)) / Xr.std(0)
    vr = (vr - vr.mean()) / vr.std()
    r = (Xr * vr[:, None]).mean(0)
    df = len(v) - C1.shape[1] - 1
    p = 2 * t_dist.sf(np.abs(r * np.sqrt(df / (1 - r ** 2))), df)
    return r, p


def fingerprint(A, B):
    """A, B: (N, edges) FC from two halves. Identification accuracy (both directions) and within - between."""
    z = lambda M: (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
    S = z(A) @ z(B).T / A.shape[1]
    acc = ((S.argmax(1) == np.arange(len(S))).mean() + (S.argmax(0) == np.arange(len(S))).mean()) / 2
    within = np.diag(S).mean()
    between = S[~np.eye(len(S), dtype=bool)].mean()
    return acc, within, between


def halves(ts_list):
    return [x[: len(x) // 2] for x in ts_list], [x[len(x) // 2:] for x in ts_list]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/tables/cohort_final.csv")
    ap.add_argument("--folds", default="outputs/full117/predictions.csv")
    ap.add_argument("--n_perm", type=int, default=0)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", default="outputs/fc_tests")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    co = pd.read_csv(a.cohort).set_index("Subject")
    subjects = co.index.tolist()
    folds = pd.read_csv(a.folds).set_index("Subject").fold.loc[subjects].to_numpy()
    conf, design = load_confounds(subjects)
    D = design.to_numpy()
    demo = np.column_stack([co.Age.values, (co.Sex == "F").astype(float).values])
    info = pd.read_csv("data/derivatives/roi_v2/schaefer200_info.csv")
    xyz = info[["x", "y", "z"]].to_numpy()
    dist = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)[IU]

    ts = {}
    for strat in ["original", "original_rerun", "preproc"]:
        ts[strat], sc = load_ts(subjects, strat)
        if len(sc):
            sc.to_csv(out / "scrubbing.csv", index=False)
            print(f"scrubbing: median {sc.pct_kept.median():.1f}% vols kept (min {sc.pct_kept.min():.1f}%); "
                  f"{(sc.pct_kept < 50).sum()} subjects < 50%", flush=True)

    conditions = {"original": ("original", "pearson"), "original_rerun": ("original_rerun", "pearson"),
                  "T1 preproc": ("preproc", "pearson"), "T2 tangent": ("original", "tangent"),
                  "T3 preproc+tangent": ("preproc", "tangent")}

    # ---- data quality (label-free)
    qrows = []
    qc_cov = np.column_stack([demo, D[:, :-1]])            # age, sex, scanner, protocol (mean FD is the target)
    fd = conf.mean_FD.to_numpy()
    for name, (strat, kind) in conditions.items():
        X = pearson_fc(ts[strat]) if kind == "pearson" else tangent_fc(ts[strat], ts[strat])
        r, p = partial_r(X, fd, qc_cov)
        h1, h2 = halves(ts[strat])
        if kind == "pearson":
            A, B = pearson_fc(h1), pearson_fc(h2)
        else:
            A, B = tangent_fc(ts[strat], h1), tangent_fc(ts[strat], h2)
        acc, w, b = fingerprint(A, B)
        qrows.append({"condition": name, "qcfc_pct_p05": 100 * (p < 0.05).mean(), "qcfc_median_abs_r": np.median(np.abs(r)),
                      "qcfc_mean_r": r.mean(), "qcfc_distance_rho": spearmanr(r, dist)[0],
                      "fingerprint_acc": acc, "within_minus_between": w - b})
        print(f"[quality] {name:20s} QC-FC %p<.05 {qrows[-1]['qcfc_pct_p05']:5.1f}  med|r| {qrows[-1]['qcfc_median_abs_r']:.3f}  "
              f"dist rho {qrows[-1]['qcfc_distance_rho']:+.3f}  ID acc {acc:.2f}  within-between {w - b:.3f}", flush=True)
    pd.DataFrame(qrows).to_csv(out / "quality.csv", index=False)

    # ---- prediction
    feats = {}
    for name, (strat, kind) in conditions.items():
        if kind == "pearson":
            X = pearson_fc(ts[strat]); feats[name] = {k: X for k in np.unique(folds)}
        else:
            feats[name] = {k: tangent_fc([ts[strat][i] for i in np.flatnonzero(folds != k)], ts[strat])
                           for k in np.unique(folds)}

    tasks = {"cdrsb": np.ones(len(co), bool), "cn_ad": co.DX.isin(["CN", "AD"]).values, "dx3": np.ones(len(co), bool)}
    deconf = {"deconf": (D, D.shape[1]), "deconf+agesex": (np.column_stack([D, demo]), D.shape[1] + 2)}
    rows, brows, oof = [], [], {}
    for task, sel in tasks.items():
        y = (co.CDRSB if task == "cdrsb" else co.DX).values
        key = {"cdrsb": "r", "dx3": "bal_acc", "cn_ad": "auc"}[task]
        for dname, (extra, n_conf) in deconf.items():
            for name in conditions:
                pred, score = run_cv(feats[name], y, folds, sel, task, extra, n_conf)
                m = metrics(y[sel], pred, score, task)
                oof[(task, dname, name)] = score if task == "cn_ad" else pred
                p = np.nan
                if a.n_perm and task != "dx3":
                    null = []
                    for _ in range(a.n_perm):
                        yp = y.copy(); yp[sel] = rng.permutation(y[sel])
                        pp, sp = run_cv(feats[name], yp, folds, sel, task, extra, n_conf)
                        null.append(metrics(yp[sel], pp, sp, task)[key])
                    p = (1 + np.sum(np.array(null) >= m[key])) / (1 + a.n_perm)
                rows.append({"task": task, "deconf": dname, "condition": name, key: m[key],
                             **{k: v for k, v in m.items() if k != key}, "perm_p": p})
                print(f"{task:6s} {dname:14s} {name:20s} {key} {m[key]:.3f}" + (f"  perm p={p:.3f}" if p == p else ""),
                      flush=True)
                if task != "dx3" and name != "original" and a.n_boot:
                    obs, lo, hi, p1 = boot_diff(y[sel], oof[(task, dname, "original")].astype(float),
                                                oof[(task, dname, name)].astype(float), task, a.n_boot, rng)
                    brows.append({"task": task, "deconf": dname, "condition": name, "metric": key,
                                  "diff_vs_original": obs, "ci_lo": lo, "ci_hi": hi, "p_one_sided": p1})
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(brows).to_csv(out / "bootstrap.csv", index=False)
    pd.DataFrame({f"{t}|{d}|{n}": v for (t, d, n), v in oof.items() if t != "cn_ad"}, index=subjects).to_csv(
        out / "predictions.csv")
    print(pd.DataFrame(brows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
