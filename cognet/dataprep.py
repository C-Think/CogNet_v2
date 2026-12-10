"""
cognet/dataprep.py  --  cleaning for CogNet_Advisory_Data.csv

Fixes found in diagnostics:
  * stray header rows left in the data (Year == 'Year')
  * mixed Year column (1-5, 'MS', 'PhD')
  * same university under many spellings
  * Student_ID is NOT a person (some IDs have 100 rows with different FSLSM profiles)
  * no way to separate the ~20% non-real rows  ->  add an `is_real` column

Usage:
    from cognet.dataprep import load_and_clean, real_only
    df, diag = load_and_clean("CogNet_Advisory_Data.csv")
    df_real = real_only(df)          # raises a clear message if is_real is missing
"""
import difflib
import os
import re
import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd

RENAME = {
    "Visual": "visual", "Sensing": "sensing", "Active": "active", "Global": "global",
    "GPA": "prior_gpa", "Course_Taken": "course_taken", "Final_Grade": "final_grade",
}
REQUIRED_NUMERIC = ["visual", "sensing", "active", "global", "prior_gpa",
                    "C_vis", "C_prac", "C_struct", "final_grade"]
UNIT_COLS = ["visual", "sensing", "active", "global", "C_vis", "C_prac", "C_struct", "final_grade"]


def _is_real_name(c) -> bool:
    return re.sub(r"[^a-z]", "", str(c).lower()) in ("isreal", "real", "realstudent", "isrealstudent")


def _norm_uni(s: str) -> str:
    s = str(s).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def canonicalize_universities(series: pd.Series, cutoff: float = 0.88) -> Tuple[pd.Series, Dict[str, str]]:
    """Merge spelling variants. Most frequent spelling in each group becomes canonical.
    Returns (canonical series, {variant: canonical}) -- inspect the mapping once by eye."""
    norm = series.fillna("unknown").map(_norm_uni)
    canon, mapping = [], {}
    for name in norm.value_counts().index:  # frequent first
        hit = difflib.get_close_matches(name, canon, n=1, cutoff=cutoff)
        if hit:
            mapping[name] = hit[0]
        else:
            canon.append(name)
            mapping[name] = name
    return norm.map(mapping), mapping


def load_and_clean(path: str, id_batch_threshold: int = 20) -> Tuple[pd.DataFrame, Dict]:
    raw = pd.read_csv(path, on_bad_lines="skip", low_memory=False)
    diag = {"original_len": len(raw)}
    df = raw.copy()
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]          # empty export columns
    df = df.rename(columns={c: "is_real" for c in df.columns if _is_real_name(c)})

    # 1. stray header rows (any column repeating its own name)
    hdr = pd.Series(False, index=df.index)
    for col in ["Timestamp", "Student_ID", "Year", "University", "Degree"]:
        if col in df.columns:
            hdr |= df[col].astype(str).str.strip().eq(col)
    diag["header_rows_dropped"] = int(hdr.sum())
    df = df[~hdr]

    df = df.rename(columns=RENAME)

    # 2. numeric coercion + range clipping
    for c in REQUIRED_NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    before = len(df)
    df = df.dropna(subset=REQUIRED_NUMERIC)
    diag["nan_rows_dropped"] = before - len(df)
    df[UNIT_COLS] = df[UNIT_COLS].clip(0.0, 1.0)
    df["prior_gpa"] = df["prior_gpa"].clip(0.0, 4.0)

    before = len(df)
    df = df.drop_duplicates()
    diag["duplicates_dropped"] = before - len(df)

    # 3. year / level
    ystr = df["Year"].astype(str).str.strip()
    df["year_num"] = pd.to_numeric(ystr, errors="coerce")
    df["level"] = np.where(ystr.str.upper().eq("PHD"), "PhD",
                   np.where(ystr.str.upper().eq("MS"), "MS", "UG"))

    # 4. universities
    df["university_canon"], uni_map = canonicalize_universities(df["University"])
    diag["university_variants"] = int(df["University"].nunique())
    diag["university_canonical"] = int(df["university_canon"].nunique())
    diag["university_map"] = uni_map
    diag["top_university_share"] = float(df["university_canon"].value_counts(normalize=True).iloc[0])

    # 5. IDs are batch tags, not people
    df["group_id"] = (df["Student_ID"].astype(str).str.lower()
                      .str.replace(r"\s+", "", regex=True))
    df["id_rows"] = df.groupby("group_id")["group_id"].transform("size")
    df["id_batch_suspect"] = df["id_rows"] >= id_batch_threshold
    diag["rows_in_batch_ids"] = int(df["id_batch_suspect"].sum())

    # 5b. collection rule: one student ID may enter MANY courses, but each (ID, course) pair only once
    key = df["group_id"] + "|" + df["course_taken"].astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    dup = key.duplicated(keep="first")
    diag["duplicate_id_course_rows_dropped"] = int(dup.sum())
    df = df.loc[~dup].copy()
    g = df.groupby("group_id").size()
    diag["students_with_multiple_courses"] = int((g > 1).sum())

    # 6. is_real flag (fill this yourself: True = collected from real students)
    if "is_real" not in df.columns:
        df["is_real"] = np.nan
    else:                                                  # accept TRUE/False/1/0/yes/no in any case
        m = {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False, "real": True, "synthetic": False}
        df["is_real"] = df["is_real"].astype(str).str.strip().str.lower().map(m)
    diag["is_real_available"] = bool(df["is_real"].notna().any())

    df = df.reset_index(drop=True)
    diag["cleaned_len"] = len(df)
    return df, diag


def real_only(df: pd.DataFrame) -> pd.DataFrame:
    if not df["is_real"].notna().any():
        warnings.warn("`is_real` column is empty -> returning ALL rows. "
                      "Add is_real (True/False) to the CSV to report real-only results.")
        return df
    return df[df["is_real"] == True].reset_index(drop=True)  # noqa: E712  (NaN rows are excluded, not treated as real)


if __name__ == "__main__":
    import sys
    d, g = load_and_clean(sys.argv[1] if len(sys.argv) > 1 else "CogNet_Advisory_Data.csv")
    for k, v in g.items():
        if k != "university_map":
            print(f"{k}: {v}")
    print(d["university_canon"].value_counts().head(8))


def real_flag_info(path: str) -> Dict:
    """Why the real-rows option is or is not available, for the app to show."""
    info = {"path": path, "available": False, "n_real": 0, "n_total": 0, "column": None, "reason": ""}
    try:
        cols = list(pd.read_csv(path, nrows=0).columns)
    except Exception as e:
        info["reason"] = f"could not read {os.path.basename(path)} ({type(e).__name__})"
        return info
    info["column"] = next((c for c in cols if _is_real_name(c)), None)
    try:
        d, g = load_and_clean(path)
    except Exception as e:
        info["reason"] = f"could not clean the data ({type(e).__name__})"
        return info
    info["n_total"] = len(d)
    if info["column"] is None:
        info["reason"] = f"no is_real column in {os.path.basename(path)} (columns: {', '.join(map(str, cols[:8]))}...)"
        return info
    vals = d["is_real"]
    info["n_real"] = int((vals == True).sum())  # noqa: E712
    n_false, n_nan = int((vals == False).sum()), int(vals.isna().sum())  # noqa: E712
    if info["n_real"] == 0 and n_false == len(d):
        info["reason"] = f"all {len(d):,} rows are simulated (Is_Real = FALSE)"
        return info
    if info["n_real"] == 0 or (n_false == 0 and n_nan == 0):
        info["reason"] = (f"column '{info['column']}' has no mix of TRUE and FALSE "
                          f"({info['n_real']} TRUE, {n_false} FALSE, {n_nan} unreadable)")
        return info
    info["available"] = True
    return info


def real_flag_status(path: str):
    """(available, n_real, n_total)."""
    i = real_flag_info(path)
    return i["available"], i["n_real"], i["n_total"]
