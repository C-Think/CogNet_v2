import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import survey_core as c


def test_standard_ils_key_each_dimension_has_11_items():
    from collections import Counter
    assert Counter(c.item_dimension(n) for n in range(1, 45)) == {d: 11 for d in c.DIM_OF_ITEM.values()}
    assert c.item_dimension(42) == "SEN_INT" and c.item_dimension(4) == "SEQ_GLO"


def test_option_a_on_seq_glo_items_is_sequential():
    raw = "".join("a" if c.item_dimension(n) == "SEQ_GLO" else "b" for n in range(1, 45))
    p = c.score_ils(raw)
    assert p["ils_seq_glo"] == 11 and p["global"] == 0.0     # all-(a) on these items = fully SEQUENTIAL
    assert p["visual"] == 0.0 and p["sensing"] == 0.0 and p["active"] == 0.0


def test_item_text_check_option_a_is_sequential():
    stem, a, b = c.split_item(c.ITEMS[3])                    # item 4
    assert "details" in a and "overall structure" in b


def test_ils_rejects_incomplete():
    with pytest.raises(ValueError):
        c.score_ils("a" * 43)


def test_features_and_grades():
    ans = {k: ["Always", "Often", "Never"] for k in c.FEATURE_ITEMS}
    assert c.feature_scores(ans)["C_vis"] == round((1 + .75 + 0) / 3, 4)
    assert c.normalise_grade("B+", "Letter Grade (A, B, C, etc.)") == round(3.3 / 4, 4)
    assert c.normalise_grade(85, "Percentage (0-100%)") == 0.85
    with pytest.raises(ValueError):
        c.normalise_grade(None, "Percentage (0-100%)")       # v1 silently saved 0.0


def test_pseudonym_stable_and_not_raw():
    a = c.pseudonymise(" 01-134 ", "NUST", "salt")
    assert a == c.pseudonymise("01-134", "nust", "salt") and "134" not in a
    assert a != c.pseudonymise("01-134", "NUST", "other-salt")


def test_validate_requires_pre_course_gpa_or_first_semester():
    base = {"Consent": "yes", "Student_ID": "S_x", "University": "NUST", "Degree": "BS CS",
            "Course_Taken": "Operating Systems", "Term_Taken": "Fall 2025", "Course_Completed": "yes"}
    assert any("CGPA" in e for e in c.validate({**base, "GPA_Timing": "start_of_term", "GPA": None}))
    assert c.validate({**base, "GPA_Timing": "first_semester", "GPA": ""}) == []
    assert c.validate({**base, "GPA_Timing": "start_of_term", "GPA": 3.1}) == []
    assert c.validate({**base, "Course_Completed": "no", "GPA_Timing": "first_semester"})


def test_row_matches_columns():
    assert len(c.build_row({})) == len(c.COLUMNS) and c.COLUMNS[:6] == ["Timestamp", "Student_ID", "University",
                                                                          "Degree", "Year", "GPA"]


def test_export_produces_exact_cognet_columns(tmp_path):
    import csv
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import export_for_cognet as ex
    p = c.score_ils("ab" * 22)
    base = {"Student_ID": "S_1", "University": "nust", "Degree": "BS Computer Science", "Year": "3", "GPA": 3.0,
            "Visual": p["visual"], "Sensing": p["sensing"], "Active": p["active"], "Global": p["global"],
            "C_vis": .5, "C_prac": .5, "C_struct": .5, "Final_Grade": .8, "Is_Real": "TRUE", "Term_Taken": "Fall 2025",
            "GPA_Timing": "start_of_term", "Course_Completed": "yes", "Attention_Check_Passed": "TRUE", "Consent": "yes"}
    src = tmp_path / "r.csv"
    with open(src, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(c.COLUMNS)
        w.writerow(c.build_row({**base, "Course_Taken": "Operating Systems"}))
        w.writerow(c.build_row({**base, "Course_Taken": "Operating Systems"}))          # duplicate
        w.writerow(c.build_row({**base, "Course_Taken": "Big Data Analytics", "Attention_Check_Passed": "FALSE"}))
    out = ex.export(str(src), str(tmp_path / "o.csv"))
    assert list(out.columns) == ex.COLUMNS and len(ex.COLUMNS) == 32 and len(out) == 1
    r = out.iloc[0]
    assert r["Course_Taken"] == "CS301 - Operating Systems"
    assert r["University_normalized"] == "National University of Sciences & Technology"
    assert r["Causal_Eligibility_Status"] == "eligible" and r["PreTreatment_GPA_Status"] == "pre_course_cgpa_reported"
