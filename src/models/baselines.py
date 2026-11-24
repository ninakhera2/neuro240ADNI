"""Linear baselines on region-level ALFF/fALFF, evaluated on the SAME outer folds as the CNN.

Tasks
  cdrsb    ridge regression on CDR-SB              -> MSE, MAE, Pearson r
  dx3      multinomial logistic, CN / MCI / AD     -> balanced accuracy
  cn_ad    binary logistic, CN vs AD (MCI dropped)  -> balanced accuracy, ROC AUC
Feature sets: {atlas} ALFF+fALFF, age+sex only, and {atlas} + age+sex.
Hyperparameters (ridge alpha / logistic C) are chosen by inner 5-fold CV on the training fold only.
Significance: label-permutation test that reruns the whole outer CV (--n_perm, default 200).

Usage (repo root):  python -m src.models.baselines
Outputs (outputs/roi_baseline/): metrics.csv, predictions.csv, coefs_{atlas}_{task}.csv
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
ALPHAS = np.logspace(-1, 5, 25)
CS = np.logspace(-4, 2, 13)


def model_for(task):
    if task == "cdrsb":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=CS, cv=5, class_weight="balanced", max_iter=5000, scoring="balanced_accuracy"))


def run_cv(X, y, folds, task):
    """Out-of-fold predictions using the given outer fold labels. Returns (pred, score_or_None, fitted models)."""
    pred = np.empty(len(y), dtype=object if task != "cdrsb" else float)
    score = np.full(len(y), np.nan)
    models = []
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        m = model_for(task).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        if task == "cn_ad":
            score[te] = m.predict_proba(X[te])[:, list(m.classes_).index("AD")]
        models.append(m)
    return pred, score, models


def metrics(y, pred, score, task):
    if task == "cdrsb":
        return {"mse": mean_squared_error(y, pred), "mae": mean_absolute_error(y, pred),
                "r": pearsonr(y, pred.astype(float))[0]}
    out = {"bal_acc": balanced_accuracy_score(y, pred)}
    if task == "cn_ad":
        out["auc"] = roc_auc_score(y == "AD", score)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/tables/cohort_final.csv")
    ap.add_argument("--cnn_preds", default="outputs/full117/predictions.csv")   # source of the outer folds
    ap.add_argument("--roi_dir", default="data/derivatives/roi")
    ap.add_argument("--atlas", nargs="+", default=["schaefer200", "aal"])
    ap.add_argument("--n_perm", type=int, default=200)
    ap.add_argument("--out", default="outputs/roi_baseline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fc", default=None, help="schaefer200_fc.npz -> adds FC (upper triangle) feature sets")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    cnn = pd.read_csv(a.cnn_preds).set_index("Subject")
    df = pd.read_csv(a.cohort).set_index("Subject").join(cnn[["fold"]], how="inner")
    assert len(df) == len(cnn), "cohort and CNN predictions disagree on subjects"
    demo = np.column_stack([df.Age.values, (df.Sex == "F").astype(float).values])

    feature_sets = {"age+sex": (demo, ["Age", "Sex_F"])}
    for atl in a.atlas:
        parts = [pd.read_csv(Path(a.roi_dir) / f"{atl}_{ch}.csv", index_col=0).loc[df.index].add_prefix(f"{ch}:")
                 for ch in ("alff", "falff")]
        roi = pd.concat(parts, axis=1)
        feature_sets[atl] = (roi.values, list(roi.columns))
        feature_sets[f"{atl}+age+sex"] = (np.column_stack([roi.values, demo]), list(roi.columns) + ["Age", "Sex_F"])

    if a.fc:   # functional connectivity: 19,900 unique region pairs (Fisher z)
        z = np.load(a.fc)
        assert list(z["subjects"]) == df.index.tolist(), "FC subjects must match cohort order"
        iu = np.triu_indices(z["fc"].shape[1], 1)
        fcf = z["fc"][:, iu[0], iu[1]]
        fc_names = [f"fc:{i}-{j}" for i, j in zip(*iu)]
        feature_sets["fc"] = (fcf, fc_names)
        X0, n0 = feature_sets["schaefer200"]
        feature_sets["schaefer200+fc"] = (np.column_stack([X0, fcf]), n0 + fc_names)

    tasks = {"cdrsb": np.ones(len(df), bool), "dx3": np.ones(len(df), bool), "cn_ad": df.DX.isin(["CN", "AD"]).values}
    rows, preds = [], df[["DX", "CDRSB", "fold"]].copy()
    for task, sel in tasks.items():
        y = (df.CDRSB if task == "cdrsb" else df.DX).values[sel]
        folds = df.fold.values[sel]
        for fs, (X, names) in feature_sets.items():
            pred, score, models = run_cv(X[sel], y, folds, task)
            m = metrics(y, pred, score, task)
            main_key = "r" if task == "cdrsb" else ("auc" if task == "cn_ad" else "bal_acc")
            null = []
            for _ in range(a.n_perm):            # permute labels within the analysed subjects, rerun outer CV
                yp = rng.permutation(y)
                pp, sp, _ = run_cv(X[sel], yp, folds, task)
                null.append(metrics(yp, pp, sp, task)[main_key])
            p = (1 + np.sum(np.array(null) >= m[main_key])) / (1 + len(null)) if a.n_perm else np.nan
            rows.append({"task": task, "features": fs, "n": int(sel.sum()), "n_features": X.shape[1], **m,
                         "perm_metric": main_key, "perm_p": p})
            print(f"{task:6s} {fs:22s} " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()) + f"  (perm p={p:.3f})")
            col = f"{task}__{fs}"
            preds.loc[df.index[sel], col] = pred
            if task == "cn_ad":
                preds.loc[df.index[sel], col + "__pAD"] = score
            if fs in a.atlas and task != "dx3":   # fold-averaged standardized coefficients, for interpretation
                coef = np.mean([np.ravel(m_.steps[-1][1].coef_) for m_ in models], axis=0)
                pd.DataFrame({"feature": names, "coef": coef}).sort_values("coef", key=abs, ascending=False) \
                    .to_csv(out / f"coefs_{fs}_{task}.csv", index=False)

    # CNN reference on the same metrics (CN-vs-AD derived from its 3-class probabilities on CN+AD subjects)
    c = cnn.loc[df.index]
    rows.append({"task": "cdrsb", "features": "CNN (full117)", "n": len(c), **metrics(c.CDRSB.values, c.cdrsb_pred.values, None, "cdrsb")})
    rows.append({"task": "dx3", "features": "CNN (full117)", "n": len(c), **metrics(c.DX.values, c.dx_pred.values, None, "dx3")})
    cs = c[c.DX.isin(["CN", "AD"])]
    rows.append({"task": "cn_ad", "features": "CNN (full117, from 3-class probs)", "n": len(cs),
                 **metrics(cs.DX.values, np.where(cs.p_AD > cs.p_CN, "AD", "CN"), (cs.p_AD / (cs.p_AD + cs.p_CN)).values, "cn_ad")})

    res = pd.DataFrame(rows)
    res.to_csv(out / "metrics.csv", index=False)
    preds.to_csv(out / "predictions.csv")
    print("\n" + res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
