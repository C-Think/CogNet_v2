"""Convert the survey's `responses_v2` sheet (downloaded as CSV or XLSX) into the exact 32-column
CogNet_Advisory_Data format used by the CogNet app.

    python scripts/export_for_cognet.py responses_v2.xlsx CogNet_real_v2.csv
    python scripts/export_for_cognet.py responses_v2.xlsx CogNet_combined.csv --append-to CogNet_Advisory_Data.csv
    python scripts/export_for_cognet.py responses_v2.xlsx out.csv --extras      # also keep Term_Taken, Course_Code ...

Rows without consent, without a completed course or with a failed attention check are dropped (counts printed).
Course and university names are mapped to the canonical names already used in CogNet_Advisory_Data.csv, so the
same course at the same university gets the same University_Course_Key.

Flag values for v2 rows (v1 rows could not establish these):
  Causal_Treatment_Status      observed_student_reported_frequency_items
  PreTreatment_GPA_Status      pre_course_cgpa_reported | first_semester_no_prior_cgpa
  Course_Enrollment_Term_Status observed_term_reported
  Causal_Eligibility_Status    eligible | ineligible:<reasons>
"""
import argparse
import re

import pandas as pd

COLUMNS = ["Student_ID", "Course_Taken", "Visual", "Sensing", "Active", "Global", "GPA", "C_vis", "C_prac",
           "C_struct", "Final_Grade", "Is_Real", "University", "Degree", "Year", "Student_ID_normalized",
           "Course_Taken_normalized", "University_normalized", "Degree_normalized", "Learner_Group_Key",
           "Learner_Profile_Consistency_Flag", "GPA_Consistency_Flag", "University_Course_Key",
           "Course_Feature_Consistency_Flag", "Learner_Course_Duplicate_Flag", "Missing_Required_Field_Flag",
           "Value_Range_Flag", "Is_Real_Source_Flag", "Causal_Treatment_Status", "PreTreatment_GPA_Status",
           "Course_Enrollment_Term_Status", "Causal_Eligibility_Status"]
EXTRAS = ["Term_Taken", "Course_Code", "Instructor_Section", "Delivery_Mode", "Credit_Hours", "Syllabus_URL",
          "GPA_Timing", "Survey_Version", "Timestamp"]
UNIT = ["Visual", "Sensing", "Active", "Global", "C_vis", "C_prac", "C_struct", "Final_Grade"]
REQUIRED = ["Student_ID", "Course_Taken", "Visual", "Sensing", "Active", "Global", "GPA", "C_vis", "C_prac",
            "C_struct", "Final_Grade", "University"]

# survey course name -> canonical name already used in CogNet_Advisory_Data.csv
COURSE_CANON = {
    "programming fundamentals": "CS101 - Programming Fundamentals",
    "object oriented programming": "CS102 - Object-Oriented Programming",
    "data structures and algorithms": "CS201 - Data Structures and Algorithms",
    "database systems": "CS202 - Database Management Systems",
    "database management systems": "CS202 - Database Management Systems",
    "discrete mathematics": "CS203 - Discrete Mathematics",
    "operating systems": "CS301 - Operating Systems",
    "computer networks": "CS302 - Computer Networks",
    "software engineering": "CS303 - Software Engineering",
    "artificial intelligence": "CS401 - Artificial Intelligence",
    "machine learning": "CS402 - Machine Learning",
    "information security": "CS403 - Computer Security",
    "computer security": "CS403 - Computer Security",
    "cyber security": "CS403 - Computer Security",
    "final year project": "CS404 - Final Year Computing Project",
}

UNI_CANON = {
    "nust": "National University of Sciences & Technology",
    "national university of sciences and technology": "National University of Sciences & Technology",
    "fast": "FAST-NUCES", "fast nuces": "FAST-NUCES", "nuces": "FAST-NUCES",
    "lums": "Lahore University of Management Sciences",
    "iobm": "Institute of Business Management", "institute of business management": "Institute of Business Management",
    "maju": "Muhammad Ali Jinnah University", "mohammad ali jinnah university": "Muhammad Ali Jinnah University",
    "muhammad ali jinnah university": "Muhammad Ali Jinnah University",
    "szabist": "Shaheed Zulfiqar Ali Bhutto Institute of Science & Technology",
    "ned": "NED University", "ned university": "NED University",
    "ned university of engineering and technology": "NED University",
    "iba": "IBA Karachi", "iba karachi": "IBA Karachi", "institute of business administration": "IBA Karachi",
    "ku": "University of Karachi", "karachi university": "University of Karachi",
    "university of karachi": "University of Karachi",
    "qau": "Quaid-i-Azam University", "quaid i azam university": "Quaid-i-Azam University",
    "giki": "Ghulam Ishaq Khan Institute of Engineering Sciences and Technology",
    "aku": "Aga Khan University", "comsats": "COMSATS University Islamabad",
    "ucp": "University of Central Punjab", "dsu": "DHA Suffa University",
    "ssuet": "Sir Syed University of Engineering & Technology",
    "sir syed university": "Sir Syed University of Engineering & Technology",
    "bahria": "Bahria University", "bahria university": "Bahria University",
    "air university": "Air University", "iqra university": "Iqra University",
    "habib university": "Habib University", "hamdard university": "Hamdard University",
    "uet lahore": "UET Lahore", "uet peshawar": "University of Engineering and Technology Peshawar",
    "mehran university": "Mehran University of Engineering & Technology",
    "muet": "Mehran University of Engineering & Technology",
}


def _key(s):
    s = str(s or "").lower().replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def canon_course(name):
    k = _key(name)
    return COURSE_CANON.get(k, str(name).strip().title() if str(name).strip().islower() else str(name).strip())


def canon_uni(name):
    k = _key(name)
    if k in UNI_CANON:
        return UNI_CANON[k]
    for alias, full in UNI_CANON.items():           # full canonical name typed directly
        if k == _key(full):
            return full
    return str(name).strip()


def read_any(path):
    if str(path).lower().endswith((".xlsx", ".xls")):
        x = pd.ExcelFile(path)
        sheet = "responses_v2" if "responses_v2" in x.sheet_names else x.sheet_names[0]
        return pd.read_excel(x, sheet, dtype=str).fillna("")
    return pd.read_csv(path, dtype=str).fillna("")


def export(src, dst, append_to=None, extras=False):
    d = read_any(src)
    n0 = len(d)
    checks = {"no consent": d["Consent"].str.lower() != "yes",
              "course not completed": d["Course_Completed"].str.lower() != "yes",
              "failed attention check": d["Attention_Check_Passed"].str.upper() != "TRUE"}
    bad = pd.Series(False, index=d.index)
    for why, m in checks.items():
        print(f"  dropped ({why}): {int((m & ~bad).sum())}")
        bad |= m
    d = d[~bad].copy()

    # canonical names and keys
    d["Course_Taken"] = d["Course_Taken"].map(canon_course)
    d["University_normalized"] = d["University"].map(canon_uni)
    d["Course_Taken_normalized"] = d["Course_Taken"]
    d["Student_ID_normalized"] = d["Student_ID"]
    d["Degree_normalized"] = d["Degree"]
    d["Learner_Group_Key"] = d["University_normalized"].str.lower() + "::" + d["Student_ID"].str.lower()
    d["University_Course_Key"] = d["University_normalized"].str.lower() + "::" + d["Course_Taken"].str.lower()
    d["Is_Real"] = "True"
    num = {c: pd.to_numeric(d[c], errors="coerce") for c in UNIT + ["GPA"]}

    # flags
    prof = d[["Visual", "Sensing", "Active", "Global"]].astype(str).agg("|".join, axis=1)
    d["Learner_Profile_Consistency_Flag"] = prof.groupby(d["Learner_Group_Key"]).transform(
        lambda s: "consistent" if s.nunique() == 1 else "inconsistent_profile_across_rows")
    d["GPA_Consistency_Flag"] = d.groupby("Learner_Group_Key")["GPA"].transform(
        lambda s: "consistent" if s.nunique() <= 1 else "varies_by_term_pre_course_cgpa")
    offer = d["University_Course_Key"] + "|" + d.get("Term_Taken", "") + "|" + d.get("Instructor_Section", "")
    feats = d[["C_vis", "C_prac", "C_struct"]].astype(str).agg("|".join, axis=1)
    d["Course_Feature_Consistency_Flag"] = feats.groupby(offer).transform(
        lambda s: "single_report_in_offering" if len(s) == 1 else
        "constant_in_observed_group" if s.nunique() == 1 else "varies_across_students_in_offering")
    dup = d.duplicated(["Learner_Group_Key", "Course_Taken"], keep="first")
    d["Learner_Course_Duplicate_Flag"] = dup.map({True: "duplicate_learner_course_row",
                                                  False: "unique_learner_course_row"})
    missing = d.apply(lambda r: [c for c in REQUIRED if str(r[c]).strip() == ""], axis=1)
    d["Missing_Required_Field_Flag"] = missing.map(lambda m: "none_detected" if not m else "missing:" + ",".join(m))
    out_rng = pd.Series(False, index=d.index)
    for c in UNIT:
        out_rng |= num[c].notna() & ~num[c].between(0, 1)
    out_rng |= num["GPA"].notna() & ~num["GPA"].between(0, 4)
    d["Value_Range_Flag"] = out_rng.map({True: "out_of_expected_range", False: "within_expected_range"})
    d["Is_Real_Source_Flag"] = "source_flagged_real"
    d["Causal_Treatment_Status"] = "observed_student_reported_frequency_items"
    first = d.get("GPA_Timing", pd.Series("", index=d.index)).eq("first_semester")
    d["PreTreatment_GPA_Status"] = first.map({True: "first_semester_no_prior_cgpa",
                                              False: "pre_course_cgpa_reported"})
    term_ok = d.get("Term_Taken", pd.Series("", index=d.index)).str.strip() != ""
    d["Course_Enrollment_Term_Status"] = term_ok.map({True: "observed_term_reported",
                                                      False: "not_observed_in_source"})

    def eligibility(i):
        why = []
        if dup[i]:
            why.append("duplicate")
        if missing[i]:
            why.append("missing_" + "_".join(missing[i]).lower())
        if out_rng[i]:
            why.append("out_of_range")
        if not term_ok[i]:
            why.append("no_term")
        return "eligible" if not why else "ineligible:" + ";".join(why)
    d["Causal_Eligibility_Status"] = [eligibility(i) for i in d.index]

    cols = COLUMNS + ([c for c in EXTRAS if c in d.columns] if extras else [])
    out = d.loc[~dup, cols]
    print(f"  dropped (duplicate student-course): {int(dup.sum())}")
    if append_to:
        old = pd.read_csv(append_to, dtype=str)
        out = pd.concat([old, out], ignore_index=True)[old.columns.tolist() + [c for c in out.columns
                                                                                if c not in old.columns]]
        print(f"appended to {append_to}: {len(old)} existing + {len(out) - len(old)} new rows")
    out.to_csv(dst, index=False)
    new = d[~dup]
    print(f"{n0} rows in, {len(new)} new rows out ({int((new['Causal_Eligibility_Status'] == 'eligible').sum())} "
          f"causally eligible), {new['Student_ID'].nunique()} students, {new['Course_Taken'].nunique()} courses, "
          f"{new['University_normalized'].nunique()} universities -> {dst}")
    per = new.groupby("Learner_Group_Key").size()
    if len(per):
        print(f"courses per student: mean {per.mean():.2f}, students with 2+ courses: {int((per >= 2).sum())}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--append-to", default=None)
    ap.add_argument("--extras", action="store_true")
    a = ap.parse_args()
    export(a.src, a.dst, a.append_to, a.extras)
