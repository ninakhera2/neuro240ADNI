"""Load each participant's ALFF/fALFF maps + labels into memory, with light 3D augmentation.

120 participants x 2 channels x 61x73x61 float32 is ~260 MB, so everything is preloaded once.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DX_TO_LABEL = {"CN": 0, "MCI": 1, "AD": 2}


def load_cohort(path):
    df = pd.read_csv(path)
    if df["Subject"].duplicated().any():
        raise ValueError("cohort.csv must have one row per participant (prevents leakage across folds)")
    df["label"] = df["DX"].map(DX_TO_LABEL)
    return df.reset_index(drop=True)


def load_volumes(cohort, maps_dir, channels, mask_path=None):
    """Return (N, C, X, Y, Z) float32 array of maps, z-scored within the brain mask per subject/channel."""
    maps_dir = Path(maps_dir)
    vols = []
    for subj in cohort["Subject"]:
        chans = []
        for ch in channels:
            f = maps_dir / f"{subj}_{ch}.nii.gz"
            if not f.exists():
                raise FileNotFoundError(f"Missing {f}")
            chans.append(np.asarray(nib.load(str(f)).dataobj, dtype=np.float32))
        vols.append(np.stack(chans))
    vols = np.stack(vols)                                         # N, C, X, Y, Z
    vols = np.nan_to_num(vols)

    if mask_path:
        mask = np.asarray(nib.load(str(mask_path)).dataobj) > 0
    else:
        mask = (vols != 0).all(axis=(0, 1))                       # voxels present in every map
    if mask.shape != vols.shape[2:]:
        raise ValueError(f"Mask shape {mask.shape} != map shape {vols.shape[2:]}")

    for i in range(vols.shape[0]):
        for c in range(vols.shape[1]):
            v = vols[i, c][mask]
            vols[i, c] = np.where(mask, (vols[i, c] - v.mean()) / (v.std() + 1e-6), 0.0)
    return vols, mask


class MapDataset(Dataset):
    def __init__(self, vols, cdrsb_z, labels, augment=None, seed=0):
        self.x = torch.from_numpy(vols)
        self.y_reg = torch.as_tensor(cdrsb_z, dtype=torch.float32)
        self.y_cls = torch.as_tensor(labels, dtype=torch.long)
        self.aug = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = self.x[i]
        if self.aug:
            if self.rng.random() < self.aug["flip_lr_prob"]:
                x = torch.flip(x, dims=[1])                       # axis 0 of the volume = left-right in MNI
            s = self.aug["max_shift"]
            if s:
                shifts = [int(v) for v in self.rng.integers(-s, s + 1, size=3)]
                x = torch.roll(x, shifts=shifts, dims=[1, 2, 3])   # background is 0, so wraparound is harmless
            if self.aug["noise_std"]:
                x = x + self.aug["noise_std"] * torch.randn_like(x)
        return x, self.y_reg[i], self.y_cls[i]
