"""Convert located cohort scans (scan_manifest.csv) from DICOM to BIDS NIfTI with dcm2niix.

Output:  data/bids/sub-{SubjectNoUnderscores}/{func,anat}/sub-X_task-rest_bold.nii.gz (+ .json)
                                                           sub-X_T1w.nii.gz (+ .json)
Skips scans not yet downloaded (empty dicom_dir) and outputs that already exist.

Usage (repo root):
    python -m src.data.locate_scans            # refresh manifest first
    python -m src.preprocessing.dicom_to_bids
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

SPEC = {"fmri": ("func", "task-rest_bold"), "t1": ("anat", "T1w")}


def bids_label(subject: str) -> str:
    return subject.replace("_", "")  # 123_S_4567 -> 123S4567


def dcm2niix_bin() -> str:
    exe = shutil.which("dcm2niix")
    if exe:
        return exe
    import dcm2niix  # pip package ships the binary
    return str(Path(dcm2niix.__file__).parent / "dcm2niix")


def convert(dicom_dir: Path, out_stem: Path, exe: str) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([exe, "-z", "y", "-b", "y", "-ba", "y", "-f", "img", "-o", tmp, str(dicom_dir)],
                       check=True, stdout=subprocess.DEVNULL)
        niis = sorted(Path(tmp).glob("img*.nii.gz"), key=lambda p: p.stat().st_size, reverse=True)
        if not niis:
            raise RuntimeError(f"dcm2niix produced no NIfTI for {dicom_dir}")
        if len(niis) > 1:
            print(f"  note: {len(niis)} outputs, keeping largest ({niis[0].name})")
        main = niis[0]
        shutil.move(main, out_stem.with_suffix(".nii.gz"))
        shutil.move(main.with_name(main.name.replace(".nii.gz", ".json")), out_stem.with_suffix(".json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/tables/scan_manifest.csv")
    ap.add_argument("--bids", default="data/bids")
    a = ap.parse_args()

    bids = Path(a.bids)
    bids.mkdir(parents=True, exist_ok=True)
    desc = bids / "dataset_description.json"
    if not desc.exists():
        desc.write_text(json.dumps({"Name": "NEURO240 ADNI rsfMRI", "BIDSVersion": "1.9.0"}, indent=2))

    exe = dcm2niix_bin()
    man = pd.read_csv(a.manifest).fillna({"dicom_dir": ""})
    done = skipped = 0
    failed = []
    for r in man.itertuples():
        if not r.dicom_dir:
            continue
        sub = bids_label(r.Subject)
        folder, suffix = SPEC[r.kind]
        stem = bids / f"sub-{sub}" / folder / f"sub-{sub}_{suffix}"
        if stem.with_suffix(".nii.gz").exists():
            skipped += 1
            continue
        print(f"{r.Subject} {r.kind} {r.image_id}")
        try:
            convert(Path(r.dicom_dir), stem, exe)
            done += 1
        except Exception as e:   # one bad series shouldn't stop the batch
            print(f"  FAILED: {e}")
            failed.append((r.Subject, r.kind, r.image_id, r.dicom_dir))
    print(f"Converted {done}, already present {skipped}, failed {len(failed)}. BIDS root: {bids}")
    for f in failed:
        print("  failed:", *f)


if __name__ == "__main__":
    main()
