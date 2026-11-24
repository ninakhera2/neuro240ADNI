"""Find the cohort's scans inside an unzipped IDA download and write a manifest.

IDA unzips to  ADNI/{Subject}/{Description}/{date_time}/I{ImageID}/*.dcm
so each scan is identified by its I{ImageID} folder name.

Usage (repo root):
    python -m src.data.locate_scans                       # report only
    python -m src.data.locate_scans --delete-unused       # also delete scans not in the cohort

Writes data/tables/scan_manifest.csv: Subject, kind (fmri/t1), image_id, dicom_dir, n_files
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/tables/cohort.csv")
    ap.add_argument("--raw", nargs="+", default=["data/raw/fmri", "data/raw/t1"])
    ap.add_argument("--out", default="data/tables/scan_manifest.csv")
    ap.add_argument("--delete-unused", action="store_true")
    a = ap.parse_args()

    cohort = pd.read_csv(a.cohort)
    wanted = {}
    for kind, col in [("fmri", "fmri_image_id"), ("t1", "t1_image_id")]:
        for subj, iid in zip(cohort["Subject"], cohort[col].astype(str)):
            wanted[iid] = (subj, kind)

    found, unused = {}, []
    for root in map(Path, a.raw):
        if not root.exists():
            continue
        for d in root.rglob("I*"):
            if d.is_dir() and d.name[1:].isdigit():
                (found.__setitem__(d.name, d) if d.name in wanted else unused.append(d))

    rows = []
    for iid, (subj, kind) in wanted.items():
        d = found.get(iid)
        rows.append({"Subject": subj, "kind": kind, "image_id": iid,
                     "dicom_dir": str(d) if d else "",
                     "n_files": sum(1 for _ in d.glob("*.dcm")) if d else 0})
    man = pd.DataFrame(rows)
    man.to_csv(a.out, index=False)

    for kind in ["fmri", "t1"]:
        m = man[man.kind == kind]
        print(f"{kind}: found {int((m.dicom_dir != '').sum())}/{len(m)}")
    missing = man[man.dicom_dir == ""]
    if len(missing):
        print(f"\nMissing {len(missing)} scans (listed in {a.out} with empty dicom_dir).")
    print(f"Not in cohort (extra visits/series): {len(unused)}")

    if a.delete_unused and unused:
        for d in unused:
            shutil.rmtree(d)
        print(f"Deleted {len(unused)} unused scan folders.")
    print(f"Manifest: {a.out}")


if __name__ == "__main__":
    main()
