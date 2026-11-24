"""Pick one rsfMRI scan (+ same-visit T1) per participant, labeled with diagnosis and CDR-SB
at that scan, and sample a balanced CN / MCI / AD cohort.

Usage (from the repo root):
    python -m src.data.select_subjects \
        --collection data/tables/OverallCollect_11_13_2026.csv \
        --dxsum data/tables/DXSUM_*.csv --cdr data/tables/CDR_*.csv \
        --n-per-group 40

Outputs (data/tables/, git-ignored):
    cohort.csv              one row per selected participant (image IDs, DX, CDR-SB, age, sex)
    download_image_ids.txt  comma-separated fMRI + T1 Image Data IDs to download from IDA
    download_subjects.txt   comma-separated Subject IDs (for IDA Advanced Search)
Prints only aggregate counts.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

RS_INCLUDE = r"rsfMRI|fcMRI|resting|rs fMRI"
RS_EXCLUDE = r"\bMB\b|extended|advanced|PASL|pCASL|DTI|repeat|P to A|P>A|\bAP\b"
T1_INCLUDE = r"MPRAGE|SPGR"
T1_EXCLUDE = r"localizer|\bND\b|repeat"
DX_MAP = {1: "CN", 2: "MCI", 3: "AD"}
CDR_BOXES = ["CDMEMORY", "CDORIENT", "CDJUDGE", "CDCOMMUN", "CDHOME", "CDCARE"]


def first_col(df, candidates, what):
    for c in candidates:
        if c in df.columns:
            return c
    raise SystemExit(f"No {what} column; tried {candidates}. Columns: {list(df.columns)[:40]}")


def load_dated(path, what):
    df = pd.read_csv(glob.glob(path)[0], low_memory=False)
    date_col = first_col(df, ["EXAMDATE", "VISDATE", "USERDATE"], f"{what} date")
    df["exam_date"] = pd.to_datetime(df[date_col], errors="coerce")
    return df.dropna(subset=["RID", "exam_date"])


def nearest(scans, table, value_cols, window):
    """For each scan, attach the table row (same RID) closest in date, if within `window` days."""
    m = scans[["scan_key", "RID", "date"]].merge(table[["RID", "exam_date"] + value_cols], on="RID")
    m["gap"] = (m["date"] - m["exam_date"]).abs().dt.days
    m = m[m["gap"] <= window].sort_values("gap").drop_duplicates("scan_key")
    return scans.merge(m[["scan_key", "gap"] + value_cols], on="scan_key", how="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True)
    ap.add_argument("--dxsum", required=True)
    ap.add_argument("--cdr", required=True)
    ap.add_argument("--out-dir", default="data/tables")
    ap.add_argument("--n-per-group", type=int, default=40)
    ap.add_argument("--visit-window", type=int, default=90)
    ap.add_argument("--t1-window", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    col = pd.read_csv(a.collection)
    col["date"] = pd.to_datetime(col["Acq Date"])
    col["RID"] = col["Subject"].str.split("_").str[-1].astype(int)

    is_f = col["Modality"].eq("fMRI")
    rs = col[is_f & col["Description"].str.contains(RS_INCLUDE, case=False)
             & ~col["Description"].str.contains(RS_EXCLUDE, case=False)].copy()
    t1 = col[col["Modality"].eq("MRI") & col["Description"].str.contains(T1_INCLUDE, case=False)
             & ~col["Description"].str.contains(T1_EXCLUDE, case=False)]
    print(f"rsfMRI scans: {len(rs)} ({rs.Subject.nunique()} subjects); T1 scans: {len(t1)}")

    # same-session T1: closest in date within t1-window
    rs["scan_key"] = rs["Image Data ID"].astype(str)
    t = rs[["scan_key", "Subject", "date"]].merge(
        t1[["Subject", "date", "Image Data ID"]].rename(columns={"date": "t1_date", "Image Data ID": "t1_image_id"}),
        on="Subject")
    t["t1_gap"] = (t["date"] - t["t1_date"]).abs().dt.days
    t = t[t["t1_gap"] <= a.t1_window].sort_values("t1_gap").drop_duplicates("scan_key")
    rs = rs.merge(t[["scan_key", "t1_image_id", "t1_gap"]], on="scan_key")
    print(f"  with T1 within {a.t1_window} d: {len(rs)} scans ({rs.Subject.nunique()} subjects)")

    # diagnosis at scan
    dx = load_dated(a.dxsum, "DXSUM")
    dx_col = first_col(dx, ["DIAGNOSIS", "DXCURREN", "DXCHANGE"], "diagnosis")
    dx["DX"] = pd.to_numeric(dx[dx_col], errors="coerce").map(DX_MAP)
    rs = nearest(rs, dx.dropna(subset=["DX"]), ["DX"], a.visit_window).rename(columns={"gap": "dx_gap"})

    # CDR-SB at scan
    cdr = load_dated(a.cdr, "CDR")
    if "CDRSB" in cdr.columns:
        cdr["CDRSB"] = pd.to_numeric(cdr["CDRSB"], errors="coerce")
    else:
        boxes = cdr[CDR_BOXES].apply(pd.to_numeric, errors="coerce").where(lambda x: x >= 0)
        cdr["CDRSB"] = boxes.sum(axis=1, min_count=len(CDR_BOXES))
    rs = nearest(rs, cdr.dropna(subset=["CDRSB"]), ["CDRSB"], a.visit_window).rename(columns={"gap": "cdr_gap"})

    rs = rs.dropna(subset=["DX", "CDRSB"])
    print(f"  with DX and CDR-SB within {a.visit_window} d: {len(rs)} scans ({rs.Subject.nunique()} subjects)")

    # one scan per participant: earliest eligible
    one = rs.sort_values("date").drop_duplicates("Subject")
    print("\nEligible participants by diagnosis at scan:\n" + one["DX"].value_counts().to_string())

    rng = np.random.default_rng(a.seed)
    parts = []
    # balance sex within each diagnosis group so sex can't act as a proxy for diagnosis
    for g in ["CN", "MCI", "AD"]:
        for sex, n in [("F", a.n_per_group // 2), ("M", a.n_per_group - a.n_per_group // 2)]:
            pool = one[(one["DX"] == g) & (one["Sex"] == sex)]
            if len(pool) < n:
                print(f"WARNING: only {len(pool)} eligible {g} {sex}")
                n = len(pool)
            parts.append(pool.iloc[rng.choice(len(pool), n, replace=False)])
    cohort = pd.concat(parts)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keep = ["Subject", "RID", "DX", "CDRSB", "Sex", "Age", "date", "Description",
            "Image Data ID", "t1_image_id", "t1_gap", "dx_gap", "cdr_gap"]
    cohort[keep].rename(columns={"Image Data ID": "fmri_image_id", "date": "scan_date"}) \
        .to_csv(out / "cohort.csv", index=False)
    ids = list(cohort["Image Data ID"].astype(str)) + list(cohort["t1_image_id"].astype(str))
    (out / "download_image_ids.txt").write_text(",".join(ids) + "\n")
    (out / "download_subjects.txt").write_text(",".join(cohort["Subject"]) + "\n")

    print(f"\nSelected {len(cohort)} participants ({len(ids)} images):")
    print(cohort.groupby("DX").agg(n=("Subject", "size"), age=("Age", "mean"),
                                   pct_female=("Sex", lambda s: 100 * (s == "F").mean()),
                                   cdrsb_mean=("CDRSB", "mean"), cdrsb_max=("CDRSB", "max"))
          .round(1).reindex(["CN", "MCI", "AD"]).to_string())
    print(f"\nWrote {out/'cohort.csv'}, {out/'download_image_ids.txt'}, {out/'download_subjects.txt'}")


if __name__ == "__main__":
    main()
