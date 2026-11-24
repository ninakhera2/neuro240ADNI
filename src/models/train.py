"""5-fold cross-validated training of the two-head 3D CNN.

Usage (repo root):  python -m src.models.train --config configs/model.yaml

Outputs (output_dir, git-ignored):
    predictions.csv   out-of-fold predictions for every participant
    metrics.csv       per-fold metrics; mean +/- SD printed at the end
    history_fold{k}.csv, model_fold{k}.pt, config.yaml
"""
import argparse
import copy
import os
import shutil

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # any 3D op missing on Apple GPU falls back to CPU
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader

from src.models.cnn3d import CNN3D
from src.models.dataset import MapDataset, load_cohort, load_volumes

LABELS = ["CN", "MCI", "AD"]


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, device, cls_weight, opt=None):
    """One pass over loader; trains if opt is given. Returns mean combined loss."""
    model.train(opt is not None)
    mse, ce = nn.MSELoss(), nn.CrossEntropyLoss()
    total, n = 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for x, y_reg, y_cls in loader:
            x, y_reg, y_cls = x.to(device), y_reg.to(device), y_cls.to(device)
            reg, cls = model(x)
            loss = mse(reg, y_reg) + cls_weight * ce(cls, y_cls)
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(x)
            n += len(x)
    return total / n


@torch.no_grad()
def predict(model, vols, device, batch_size=8):
    model.eval()
    regs, probs = [], []
    for i in range(0, len(vols), batch_size):
        reg, cls = model(torch.from_numpy(vols[i:i + batch_size]).to(device))
        regs.append(reg.cpu().numpy())
        probs.append(torch.softmax(cls, 1).cpu().numpy())
    return np.concatenate(regs), np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    dc, mc, tc, ac = cfg["data"], cfg["model"], cfg["train"], cfg["augment"]

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config.yaml")
    seed_all(tc["seed"])
    device = pick_device()
    print(f"device: {device}")

    cohort = load_cohort(dc["cohort"])
    vols, mask = load_volumes(cohort, dc["maps_dir"], dc["channels"], dc.get("mask"))
    y = cohort["CDRSB"].to_numpy(np.float32)
    lab = cohort["label"].to_numpy()
    print(f"{len(cohort)} participants, input {vols.shape[1:]}, {int(mask.sum())} brain voxels")

    skf = StratifiedKFold(n_splits=tc["folds"], shuffle=True, random_state=tc["seed"])
    preds, metrics = [], []
    for k, (trval_idx, test_idx) in enumerate(skf.split(np.zeros(len(lab)), lab)):
        tr_idx, va_idx = train_test_split(trval_idx, test_size=tc["val_frac"], stratify=lab[trval_idx],
                                          random_state=tc["seed"] + k)
        # standardize CDR-SB with training-fold stats only (no peeking at val/test)
        mu, sd = y[tr_idx].mean(), y[tr_idx].std() + 1e-6
        z = (y - mu) / sd

        tr_ds = MapDataset(vols[tr_idx], z[tr_idx], lab[tr_idx], augment=ac, seed=tc["seed"] + k)
        va_ds = MapDataset(vols[va_idx], z[va_idx], lab[va_idx])
        tr_dl = DataLoader(tr_ds, batch_size=tc["batch_size"], shuffle=True)
        va_dl = DataLoader(va_ds, batch_size=tc["batch_size"])

        model = CNN3D(in_channels=vols.shape[1], channels=mc["channels"], dropout=mc["dropout"]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])

        best, best_state, wait, hist = np.inf, None, 0, []
        for ep in range(tc["epochs"]):
            tr_loss = run_epoch(model, tr_dl, device, tc["cls_weight"], opt)
            va_loss = run_epoch(model, va_dl, device, tc["cls_weight"])
            hist.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss})
            if va_loss < best:
                best, best_state, wait = va_loss, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= tc["patience"]:
                    break
        model.load_state_dict(best_state)
        pd.DataFrame(hist).to_csv(out / f"history_fold{k}.csv", index=False)
        torch.save(best_state, out / f"model_fold{k}.pt")

        reg_z, prob = predict(model, vols[test_idx], device)
        reg = reg_z * sd + mu                                     # back to CDR-SB units
        pred_lab = prob.argmax(1)
        yt, lt = y[test_idx], lab[test_idx]
        m = {
            "fold": k, "epochs_run": len(hist), "best_val_loss": best,
            "cdrsb_mse": mean_squared_error(yt, reg),
            "cdrsb_mae": mean_absolute_error(yt, reg),
            "cdrsb_r": pearsonr(yt, reg)[0] if np.std(reg) > 0 else np.nan,
            "mse_predict_train_mean": mean_squared_error(yt, np.full_like(yt, mu)),   # trivial baseline
            "dx_acc": accuracy_score(lt, pred_lab),
            "dx_bal_acc": balanced_accuracy_score(lt, pred_lab),
        }
        metrics.append(m)
        print(f"fold {k}: stopped @ {len(hist)} ep | MSE {m['cdrsb_mse']:.2f} "
              f"(predict-mean {m['mse_predict_train_mean']:.2f}) | r {m['cdrsb_r']:.2f} | "
              f"bal acc {m['dx_bal_acc']:.2f}")

        p = cohort.loc[test_idx, ["Subject", "DX", "CDRSB"]].copy()
        p["fold"], p["cdrsb_pred"], p["dx_pred"] = k, reg, [LABELS[i] for i in pred_lab]
        for j, name in enumerate(LABELS):
            p[f"p_{name}"] = prob[:, j]
        preds.append(p)

    pd.concat(preds).to_csv(out / "predictions.csv", index=False)
    mdf = pd.DataFrame(metrics)
    mdf.to_csv(out / "metrics.csv", index=False)
    summ = mdf.drop(columns=["fold"]).agg(["mean", "std"]).T.round(3)
    print("\nCross-validated performance (mean +/- SD over folds):\n" + summ.to_string())
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
