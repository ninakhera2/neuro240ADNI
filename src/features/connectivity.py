"""Subject-specific functional connectivity (FC) on the Schaefer-200 atlas, plus atlas metadata.

Regional time series come from light_preproc --atlas_ts. Each is band-pass filtered to 0.01-0.08 Hz
(the same band as ALFF), Pearson-correlated, and Fisher z-transformed (arctanh).

Usage (repo root):  python -m src.features.connectivity
Outputs (data/derivatives/roi_v2/):
  schaefer200_fc.npz     fc (N, 200, 200) Fisher z, diagonal 0; subjects (N,)
  schaefer200_info.csv   region label, network (Yeo-7), hemisphere, centroid x/y/z (MNI mm)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from nilearn import datasets, plotting
from nilearn.signal import clean

NETWORKS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


def atlas_info():
    a = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2, verbose=0)
    labels = [l.decode() if isinstance(l, bytes) else l for l in a.labels]
    labels = [l for l in labels if l.lower() != "background"]
    xyz = plotting.find_parcellation_cut_coords(a.maps)          # centroids, in label order 1..200
    return pd.DataFrame({"region": labels,
                         "hemi": [l.split("_")[1] for l in labels],
                         "network": [l.split("_")[2] for l in labels],
                         "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/tables/cohort_final.csv")
    ap.add_argument("--ts_dir", default="data/derivatives/alff_v2")
    ap.add_argument("--out", default="data/derivatives/roi_v2")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    info = atlas_info()
    assert set(info.network) == set(NETWORKS), set(info.network)
    info.to_csv(out / "schaefer200_info.csv", index=False)

    subjects = pd.read_csv(a.cohort).Subject.tolist()
    tr = pd.read_csv(Path(a.ts_dir) / "qc.csv").set_index("Subject").TR
    fcs = []
    for s in subjects:
        ts = np.load(Path(a.ts_dir) / f"{s}_schaefer200_ts.npy").astype(float)
        ts = clean(ts, detrend=True, standardize="zscore_sample", low_pass=0.08, high_pass=0.01, t_r=float(tr[s]))
        fc = np.arctanh(np.clip(np.corrcoef(ts.T), -0.999, 0.999))
        np.fill_diagonal(fc, 0.0)
        if not np.isfinite(fc).all():
            raise ValueError(f"{s}: non-finite FC (empty region?)")
        fcs.append(fc.astype(np.float32))
    fcs = np.stack(fcs)
    np.savez_compressed(out / "schaefer200_fc.npz", fc=fcs, subjects=np.array(subjects))
    iu = np.triu_indices(200, 1)
    print(f"{len(subjects)} subjects; mean FC (z) {fcs[:, iu[0], iu[1]].mean():.3f}; saved to {out}/")


if __name__ == "__main__":
    main()
