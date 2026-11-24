"""Region-level ALFF/fALFF features for the linear baselines.

Each subject's maps are z-scored within the common brain mask, as the CNN does (src/models/dataset.py),
then averaged within each atlas region. Regions with too little coverage in the common mask are dropped.

Usage (repo root):  python -m src.features.parcellate --atlas schaefer200 aal
Outputs:  data/derivatives/roi/{atlas}_{alff,falff}.csv   (rows = Subject, columns = region labels)
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets, image

from src.models.dataset import load_volumes

MIN_COVERAGE = 0.5   # keep a region only if >= 50% of its voxels fall inside the common mask


def fetch_atlas(name):
    if name == "schaefer200":
        a = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2)
        labels = [l.decode() if isinstance(l, bytes) else l for l in a.labels]
        labels = [l for l in labels if l.lower() != "background"]
        return a.maps, list(range(1, 201)), labels
    if name == "aal":
        a = datasets.fetch_atlas_aal()
        return a.maps, [int(i) for i in a.indices], list(a.labels)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/tables/cohort_final.csv")
    ap.add_argument("--maps_dir", default="data/derivatives/alff")
    ap.add_argument("--atlas", nargs="+", default=["schaefer200", "aal"])
    ap.add_argument("--out", default="data/derivatives/roi")
    a = ap.parse_args()

    cohort = pd.read_csv(a.cohort)
    channels = ["alff", "falff"]
    vols, mask = load_volumes(cohort, a.maps_dir, channels)          # (N, C, X, Y, Z), z-scored in mask
    ref = nib.load(str(Path(a.maps_dir) / f"{cohort.Subject.iloc[0]}_alff.nii.gz"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    for name in a.atlas:
        maps, ids, labels = fetch_atlas(name)
        atl = image.resample_to_img(maps, ref, interpolation="nearest")
        atl = np.asarray(atl.dataobj).astype(int)
        keep, keep_labels = [], []
        for rid, lab in zip(ids, labels):
            region = atl == rid
            if region.sum() and (region & mask).sum() / region.sum() >= MIN_COVERAGE:
                keep.append(region & mask); keep_labels.append(lab)
        print(f"{name}: kept {len(keep)}/{len(ids)} regions (>= {MIN_COVERAGE:.0%} in common mask)")
        for c, ch in enumerate(channels):
            feats = np.stack([[vols[i, c][r].mean() for r in keep] for i in range(len(cohort))])
            pd.DataFrame(feats, index=cohort.Subject, columns=keep_labels).to_csv(out / f"{name}_{ch}.csv")


if __name__ == "__main__":
    main()
