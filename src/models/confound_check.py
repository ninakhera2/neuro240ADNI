"""Scanner / protocol / motion confound analysis for the region-level ridge & logistic baselines.

Confounds: scanner manufacturer (from BIDS JSON), acquisition protocol (number of volumes: 135 = ADNI-2,
192 / 195 = ADNI-3 variants), and mean framewise displacement.

  1. confounds-only model: how well do scanner/protocol/motion alone predict the targets?
  2. scanner decodability: can FC / ALFF predict the scanner manufacturer?
  3. deconfounded models: every feature is residualized on the confounds (optionally + age/sex) (fit on the training fold only),
     then the same ridge / logistic models as src/models/baselines.py are run on the same outer folds.

Usage (repo root):  python -m src.models.confound_check [--n_perm 100]
Outputs: outputs/confound_check/metrics.csv, confounds.csv
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression, LogisticRegressionCV, RidgeCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.baselines import ALPHAS, CS, metrics


def subject_id(bids_label):
    s = bids_label.replace("sub-", "")
    return f"{s[:3]}_S_{s[4:]}"


def load_confounds(subjects, bids="data/bids", qc="data/derivatives/alff_v2/qc.csv"):
    maker = {}
    for f in glob.glob(f"{bids}/sub-*/func/*_bold.json"):
        maker[subject_id(Path(f).parts[-3])] = json.load(open(f)).get("Manufacturer", "unknown")
    q = pd.read_csv(qc).set_index("Subject").loc[subjects]
    c = pd.DataFrame({"maker": [maker[s] for s in subjects], "n_vols": q.n_vols.values,
                      "mean_FD": q.mean_FD.values}, index=subjects)
    design = pd.get_dummies(c[["maker"]].assign(protocol=c.n_vols.astype(str)), drop_first=True).astype(float)
    design["mean_FD"] = c.mean_FD
    return c, design


class Residualize(BaseEstimator, TransformerMixin):
    """Removes the linear effect of the confound columns (the LAST n_conf columns of X) from the other columns.
    Fit on training data only; the confound columns themselves are dropped."""

    def __init__(self, n_conf):
        self.n_conf = n_conf

    def fit(self, X, y=None):
        self.lr_ = LinearRegression().fit(X[:, -self.n_conf:], X[:, :-self.n_conf])
        return self

    def transform(self, X):
        return X[:, :-self.n_conf] - self.lr_.predict(X[:, -self.n_conf:])


def model_for(task, n_conf=0):
    steps = [Residualize(n_conf)] if n_conf else []
    est = RidgeCV(alphas=ALPHAS) if task == "cdrsb" else LogisticRegressionCV(
        Cs=CS, cv=5, class_weight="balanced", max_iter=5000, scoring="balanced_accuracy")
    return make_pipeline(*steps, StandardScaler(), est)


def run_cv(X, y, folds, task, n_conf):
    pred = np.empty(len(y), dtype=float if task == "cdrsb" else object)
    score = np.full(len(y), np.nan)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        m = model_for(task, n_conf).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        if task == "cn_ad":
            score[te] = m.predict_proba(X[te])[:, list(m.classes_).index("AD")]
    return pred, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/tables/cohort_final.csv")
    ap.add_argument("--folds", default="outputs/full117/predictions.csv")
    ap.add_argument("--roi_dir", default="data/derivatives/roi_v2")
    ap.add_argument("--n_perm", type=int, default=0)
    ap.add_argument("--perm_sets", nargs="+", default=["FC (deconf.)", "FC (deconf. + age/sex)"])
    ap.add_argument("--out", default="outputs/confound_check")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    co = pd.read_csv(a.cohort).set_index("Subject")
    folds = pd.read_csv(a.folds).set_index("Subject").fold.loc[co.index].to_numpy()
    conf, design = load_confounds(co.index.tolist())
    conf.join(co[["DX"]]).to_csv(out / "confounds.csv")
    D = design.to_numpy()
    roi = Path(a.roi_dir)
    alff = pd.concat([pd.read_csv(roi / f"schaefer200_{c}.csv", index_col=0).loc[co.index] for c in ("alff", "falff")], axis=1).values
    z = np.load(roi / "schaefer200_fc.npz"); iu = np.triu_indices(200, 1)
    fc = z["fc"][:, iu[0], iu[1]]
    demo = np.column_stack([co.Age.values, (co.Sex == "F").astype(float).values])

    # 2) scanner decodability (balanced accuracy, chance = 1/3), same outer folds
    print("Can the features identify the scanner manufacturer? (balanced acc, chance 0.33)")
    for name, X in [("ALFF", alff), ("FC", fc)]:
        y = conf.maker.values
        pred, _ = run_cv(X, y, folds, "dx3", 0)
        print(f"  {name}: {balanced_accuracy_score(y, pred):.3f}")

    feature_sets = {"confounds only": (D, 0), "age+sex+confounds": (np.column_stack([demo, D]), 0),
                    "ALFF": (alff, 0), "FC": (fc, 0), "ALFF+FC": (np.column_stack([alff, fc]), 0),
                    "ALFF (deconf.)": (np.column_stack([alff, D]), D.shape[1]),
                    "FC (deconf.)": (np.column_stack([fc, D]), D.shape[1]),
                    "ALFF+FC (deconf.)": (np.column_stack([alff, fc, D]), D.shape[1]),
                    "FC (deconf. + age/sex)": (np.column_stack([fc, D, demo]), D.shape[1] + 2)}
    tasks = {"cdrsb": np.ones(len(co), bool), "dx3": np.ones(len(co), bool), "cn_ad": co.DX.isin(["CN", "AD"]).values}
    rows = []
    for task, sel in tasks.items():
        y = (co.CDRSB if task == "cdrsb" else co.DX).values[sel]
        key = {"cdrsb": "r", "dx3": "bal_acc", "cn_ad": "auc"}[task]
        for fs, (X, n_conf) in feature_sets.items():
            pred, score = run_cv(X[sel], y, folds[sel], task, n_conf)
            m = metrics(y, pred, score, task)
            p = np.nan
            if a.n_perm and fs in a.perm_sets:
                null = []
                for _ in range(a.n_perm):
                    yp = rng.permutation(y)
                    pp, sp = run_cv(X[sel], yp, folds[sel], task, n_conf)
                    null.append(metrics(yp, pp, sp, task)[key])
                p = (1 + np.sum(np.array(null) >= m[key])) / (1 + a.n_perm)
            rows.append({"task": task, "features": fs, key: m[key], **{k: v for k, v in m.items() if k != key},
                         "perm_p": p})
            print(f"{task:6s} {fs:22s} {key} {m[key]:.3f}" + (f"  perm p={p:.3f}" if p == p else ""), flush=True)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
