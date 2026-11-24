"""Train/evaluate the region-level deep models (GNN, transformer, painted CNN) under one shared protocol.

Protocol (identical for every model and feature set):
  - outer folds: the voxel CNN's 5 folds (outputs/full117/predictions.csv), so all models see the same test sets
  - inner split: 20% of each training fold (stratified by DX) for early stopping / model selection
  - loss: MSE(CDR-SB, standardized on training fold) + CE(CN/MCI/AD)
  - AdamW, batch 16, up to 300 epochs, patience 30; Gaussian noise (0.1 SD) on subject features as augmentation
  - 5 seeds per fold; test predictions are the seed-average (ensemble)
  - transformer: depth 1 by default; depth 2 used in a fold only if its mean validation loss is lower

Feature sets
  alff     ALFF + fALFF per region; graph / attention structure = training-fold GROUP-MEAN FC (same for everyone)
  alff_fc  + each region's mean FC to the 7 networks; graph / attention bias = the subject's OWN FC
  fc_rows  ALFF + fALFF + each region's FULL FC row (200 values) as its token / node features
           (Brain Network Transformer-style input); graph / attention bias = the subject's own FC

Time-window augmentation (--window 0.7): for FC feature sets, every training batch recomputes each subject's FC
from a random contiguous window covering that fraction of the scan. Validation/test always use the full scan.

Deconfounding (--deconf scanner | scanner_agesex): ALFF/fALFF and every FC edge are residualized on scanner
maker + protocol + mean FD [+ age, sex], fit on the training subjects of each fold (see confound_check.py).

Usage (repo root):  python -m src.models.train_roi --model gnn --features alff_fc [--deconf scanner] [--window 0.7]
Outputs: outputs/deep/{model}_{features}/ predictions.csv, metrics.csv, fold_log.csv [, attention.csv]
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from nilearn import datasets, image
from scipy.stats import pearsonr
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

from src.features.connectivity import NETWORKS
from src.models.roi_models import PaintedCNN, RegionGNN, RegionTransformer

LABELS = ["CN", "MCI", "AD"]


def load_timeseries(subjects, ts_dir="data/derivatives/alff_v2"):
    """Band-passed (0.01-0.08 Hz), z-scored Schaefer-200 time series, cleaned exactly as for the saved FC."""
    from nilearn.signal import clean
    tr = pd.read_csv(Path(ts_dir) / "qc.csv").set_index("Subject").TR
    return [clean(np.load(Path(ts_dir) / f"{s}_schaefer200_ts.npy").astype(float), detrend=True,
                  standardize="zscore_sample", low_pass=0.08, high_pass=0.01, t_r=float(tr[s])) for s in subjects]


def window_fc(ts_list, idx, frac, rng):
    """FC (Fisher z, diag 0) from a random contiguous window of each subject's time series. -> (len(idx), 200, 200)"""
    out = []
    for i in idx:
        ts = ts_list[i]
        w = max(int(round(frac * len(ts))), 20)
        s0 = rng.integers(0, len(ts) - w + 1)
        fc = np.arctanh(np.clip(np.corrcoef(ts[s0:s0 + w].T), -0.999, 0.999))
        np.fill_diagonal(fc, 0.0)
        out.append(fc)
    return np.stack(out).astype(np.float32)


def load_data(roi_dir, cohort_path, folds_path):
    roi_dir = Path(roi_dir)
    co = pd.read_csv(cohort_path)
    folds = pd.read_csv(folds_path).set_index("Subject").fold.loc[co.Subject].to_numpy()
    info = pd.read_csv(roi_dir / "schaefer200_info.csv")
    alff = pd.read_csv(roi_dir / "schaefer200_alff.csv", index_col=0).loc[co.Subject]
    falff = pd.read_csv(roi_dir / "schaefer200_falff.csv", index_col=0).loc[co.Subject]
    assert list(alff.columns) == list(info.region), "ROI csv columns must be the 200 Schaefer regions in order"
    z = np.load(roi_dir / "schaefer200_fc.npz")
    assert list(z["subjects"]) == co.Subject.tolist()
    net = np.stack([(info.network == n).to_numpy() for n in NETWORKS], 1).astype(np.float32)   # (200, 7)
    return dict(co=co, folds=folds, info=info, fc=z["fc"], net=net,
                alff=np.stack([alff.values, falff.values], -1).astype(np.float32))           # (N, 200, 2)


def fc_to_networks(fc, net):
    """(N, 200, 200) -> (N, 200, 7): each region's mean FC to the regions of each network (diagonal is 0)."""
    counts = net.sum(0)                                     # regions per network
    s = fc @ net                                            # sum over partner regions in each network
    self_net = net[None]                                    # remove the region itself from its own network's count
    return (s / np.maximum(counts[None, None] - self_net, 1)).astype(np.float32)


class Featurizer:
    """Builds model inputs. Everything data-dependent is fit on the TRAINING subjects of the fold only:
    confound regression (ALFF/fALFF and each FC edge on scanner/protocol/FD [+ age/sex]; the training mean is kept
    so FC stays on its usual scale) and per-(region, feature) standardization. transform() can then be applied to
    any FC matrices, e.g. time-window FC during augmentation, using the same fitted parameters."""

    def __init__(self, d, features, tr_idx, conf=None):
        self.features, self.net, self.conf = features, d["net"], conf
        self.iu = np.triu_indices(d["fc"].shape[1], 1)
        self.pos = np.concatenate([d["info"][["x", "y", "z"]].to_numpy() / 50.0, d["net"]], 1).astype(np.float32)
        if conf is not None:
            self.cmean = conf[tr_idx].mean(0)
            c = conf[tr_idx] - self.cmean
            a = d["alff"].reshape(len(d["alff"]), -1)
            e = d["fc"][:, self.iu[0], self.iu[1]]
            self.b_alff = np.linalg.lstsq(c, a[tr_idx] - a[tr_idx].mean(0), rcond=None)[0]
            self.b_fc = np.linalg.lstsq(c, e[tr_idx] - e[tr_idx].mean(0), rcond=None)[0]
        all_idx = np.arange(len(d["alff"]))
        self.alff = self._deconf(d["alff"].reshape(len(all_idx), -1), all_idx, "b_alff").reshape(d["alff"].shape)
        fc = self.deconf_fc(d["fc"], all_idx)
        var = self._var(self.alff, fc)
        self.mu, self.sd = var[tr_idx].mean(0), var[tr_idx].std(0) + 1e-6
        self.group_fc = fc[tr_idx].mean(0)
        self.n_var = var.shape[-1]
        self.x, self.fc = self._assemble(var, fc)

    def _deconf(self, flat, idx, which):
        if self.conf is None:
            return flat.astype(np.float32)
        return (flat - (self.conf[idx] - self.cmean) @ getattr(self, which)).astype(np.float32)

    def deconf_fc(self, fc, idx):
        e = self._deconf(fc[:, self.iu[0], self.iu[1]], idx, "b_fc")
        out = np.zeros(fc.shape, np.float32)
        out[:, self.iu[0], self.iu[1]] = e
        return out + out.transpose(0, 2, 1)

    def _var(self, alff, fc):
        if self.features == "alff":
            return alff
        if self.features == "alff_fc":
            return np.concatenate([alff, fc_to_networks(fc, self.net)], -1)
        if self.features == "fc_rows":
            return np.concatenate([alff, fc], -1)
        raise ValueError(self.features)

    def _assemble(self, var, fc):
        var = (var - self.mu) / self.sd
        x = np.concatenate([var, np.broadcast_to(self.pos, (len(var),) + self.pos.shape)], -1).astype(np.float32)
        if self.features == "alff":   # nobody gets their own FC: training-fold group mean for every subject
            fc = np.broadcast_to(self.group_fc, fc.shape)
        return x, np.ascontiguousarray(fc, dtype=np.float32)

    def transform(self, idx, fc_raw):
        """Inputs for subjects idx from new (raw) FC matrices, e.g. time-window FC."""
        fc = self.deconf_fc(fc_raw, idx)
        return self._assemble(self._var(self.alff[idx], fc), fc)


def label_grid(mm=6):
    atl = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2, verbose=0).maps
    g = np.asarray(image.resample_img(atl, target_affine=np.diag([mm] * 3), interpolation="nearest",
                                      force_resample=True, copy_header=True).dataobj).astype(int)
    nz = np.argwhere(g > 0)
    lo, hi = nz.min(0), nz.max(0) + 1
    return g[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]


def make_model(name, d_in, n_var, net, depth, grid):
    if name == "gnn":
        return RegionGNN(d_in, torch.as_tensor(net))
    if name == "transformer":
        return RegionTransformer(d_in, depth=depth, fc_bias=FEATURES != "alff")
    if name == "cnn":
        return PaintedCNN(n_var, grid)
    raise ValueError(name)


def forward(model, name, x, fc, n_var):
    return model(x[..., :n_var] if name == "cnn" else x, fc)   # CNN gets only subject features; position = the grid


def train_one(name, feat, yz, lab, tr, va, net, depth, grid, seed, device, a, ts_list=None):
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    x, fc, n_var = feat.x, feat.fc, feat.n_var
    model = make_model(name, x.shape[-1], n_var, net, depth, grid).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    X, F = torch.from_numpy(x).to(device), torch.from_numpy(fc).to(device)
    Y, L = torch.from_numpy(yz).to(device), torch.from_numpy(lab).to(device)
    var_mask = (torch.arange(X.shape[-1], device=device) < n_var).float()
    mse, ce = nn.MSELoss(), nn.CrossEntropyLoss()
    augment_windows = ts_list is not None and a.window < 1 and feat.features != "alff"

    def batch_loss(idx, train):
        if train and augment_windows:
            xb, fb = feat.transform(idx, window_fc(ts_list, idx, a.window, rng))
            xb, fb = torch.from_numpy(xb).to(device), torch.from_numpy(fb).to(device)
        else:
            xb, fb = X[idx], F[idx]
        if train:
            xb = xb + a.noise * torch.randn_like(xb) * var_mask
        r, c = forward(model, name, xb, fb, n_var)
        return mse(r, Y[idx]) + ce(c, L[idx])

    best, state, wait = np.inf, None, 0
    for ep in range(a.epochs):
        model.train()
        for b in np.array_split(rng.permutation(tr), int(np.ceil(len(tr) / a.batch))):
            opt.zero_grad(); loss = batch_loss(b, True); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = batch_loss(va, False).item()
        if v < best - 1e-4:
            best, state, wait = v, copy.deepcopy(model.state_dict()), 0
        elif (wait := wait + 1) >= a.patience:
            break
    model.load_state_dict(state)
    model.eval()
    return model, best, ep + 1


def metrics(y, pred, lab_true, prob):
    lt = np.array(lab_true); pl = np.array(LABELS)[prob.argmax(1)]
    cnad = np.isin(lt, ["CN", "AD"])
    pad = prob[cnad, 2] / (prob[cnad, 2] + prob[cnad, 0])
    return {"mse": mean_squared_error(y, pred), "mae": mean_absolute_error(y, pred), "r": pearsonr(y, pred)[0],
            "dx3_bal_acc": balanced_accuracy_score(lt, pl),
            "cn_ad_bal_acc": balanced_accuracy_score(lt[cnad], np.where(pad > 0.5, "AD", "CN")),
            "cn_ad_auc": roc_auc_score(lt[cnad] == "AD", pad)}


def main():
    global FEATURES
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gnn", "transformer", "cnn"])
    ap.add_argument("--features", required=True, choices=["alff", "alff_fc", "fc_rows"])
    ap.add_argument("--roi_dir", default="data/derivatives/roi_v2")
    ap.add_argument("--cohort", default="data/tables/cohort_final.csv")
    ap.add_argument("--folds", default="outputs/full117/predictions.csv")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--deconf", default="none", choices=["none", "scanner", "scanner_agesex"],
                    help="remove scanner maker + protocol + mean FD [+ age, sex] from all inputs, per training fold")
    ap.add_argument("--window", type=float, default=1.0,
                    help="<1: time-window FC augmentation, window = this fraction of the scan (FC feature sets only)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    FEATURES = a.features
    suffix = ("" if a.deconf == "none" else f"_deconf-{a.deconf}") + ("" if a.window >= 1 else f"_win{a.window:g}")
    out = Path(a.out or f"outputs/deep/{a.model}_{a.features}{suffix}"); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if a.model == "cnn" and torch.backends.mps.is_available() else "cpu")
    t0 = time.time()

    d = load_data(a.roi_dir, a.cohort, a.folds)
    conf = None
    if a.deconf != "none":
        from src.models.confound_check import load_confounds
        _, design = load_confounds(d["co"].Subject.tolist())
        conf = design.to_numpy(float)
        if a.deconf == "scanner_agesex":
            conf = np.column_stack([conf, d["co"].Age.values, (d["co"].Sex == "F").astype(float).values])
    co, folds = d["co"], d["folds"]
    y = co.CDRSB.to_numpy(np.float32)
    lab = co.DX.map({l: i for i, l in enumerate(LABELS)}).to_numpy(np.int64)
    grid = label_grid() if a.model == "cnn" else None
    depths = [1, 2] if a.model == "transformer" else [None]
    ts_list = load_timeseries(co.Subject) if a.window < 1 and a.features != "alff" else None

    reg_all, prob_all, attn_rows, log = np.zeros(len(co)), np.zeros((len(co), 3)), [], []
    for k in range(5):
        te = np.where(folds == k)[0]
        trval = np.where(folds != k)[0]
        tr, va = train_test_split(trval, test_size=a.val_frac, stratify=lab[trval], random_state=42 + k)
        feat = Featurizer(d, a.features, tr, conf)
        x, fc, n_var = feat.x, feat.fc, feat.n_var
        mu, sd = y[tr].mean(), y[tr].std() + 1e-6
        yz = ((y - mu) / sd).astype(np.float32)

        runs = {}
        for depth in depths:
            runs[depth] = [train_one(a.model, feat, yz, lab, tr, va, d["net"], depth, grid, 1000 * k + s,
                                     device, a, ts_list) for s in range(a.seeds)]
        val = {dp: np.mean([r[1] for r in rs]) for dp, rs in runs.items()}
        chosen = 2 if a.model == "transformer" and val[2] < val[1] else depths[0]

        regs, probs, attns = [], [], []
        X, F = torch.from_numpy(x[te]).to(device), torch.from_numpy(fc[te]).to(device)
        with torch.no_grad():
            for model, _, _ in runs[chosen]:
                r, c = forward(model, a.model, X, F, n_var)
                regs.append(r.cpu().numpy()); probs.append(c.softmax(1).cpu().numpy())
                if a.model == "transformer":
                    attns.append(model.cls_attention().cpu().numpy())
        reg_all[te] = np.mean(regs, 0) * sd + mu
        prob_all[te] = np.mean(probs, 0)
        if attns:
            attn_rows.append(pd.DataFrame(np.mean(attns, 0), index=co.Subject.iloc[te], columns=d["info"].region))
        n_params = sum(p.numel() for p in runs[chosen][0][0].parameters())
        log.append({"fold": k, "chosen_depth": chosen, **{f"val_loss_depth{dp}": v for dp, v in val.items()},
                    "mean_epochs": np.mean([r[2] for r in runs[chosen]]), "n_params": n_params,
                    "fold_r": pearsonr(y[te], reg_all[te])[0]})
        print(f"fold {k}: " + "  ".join(f"{kk} {vv:.3f}" if isinstance(vv, float) else f"{kk} {vv}"
                                        for kk, vv in log[-1].items() if kk != "fold"), flush=True)

    p = co[["Subject", "DX", "CDRSB"]].copy()
    p["fold"], p["cdrsb_pred"] = folds, reg_all
    for j, l in enumerate(LABELS):
        p[f"p_{l}"] = prob_all[:, j]
    p.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(log).to_csv(out / "fold_log.csv", index=False)
    if attn_rows:
        pd.concat(attn_rows).to_csv(out / "attention.csv")
    m = {"model": a.model, "features": a.features, "deconf": a.deconf, "window": a.window, **metrics(y, reg_all, co.DX, prob_all),
         "minutes": round((time.time() - t0) / 60, 1)}
    pd.DataFrame([m]).to_csv(out / "metrics.csv", index=False)
    print("  ".join(f"{kk} {vv:.3f}" if isinstance(vv, float) else f"{kk} {vv}" for kk, vv in m.items()))


if __name__ == "__main__":
    main()
