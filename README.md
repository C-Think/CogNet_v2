# CogNet Advisor: research data collection (survey v2)

One submission = one **(student, completed course)** pair. Data goes to the worksheet `responses_v2` in the Google
Sheet `CogNet_Advisory_Data` (created automatically with headers on first use; v1 data on `sheet1` is untouched).

## What changed from v1 and why (causal-analysis requirements)
| v1 | v2 | Why |
|---|---|---|
| Option (a) on Sequential/Global items scored towards **Global** | Scored towards **Sequential** (standard Felder-Soloman key) | v1's `Global` column was really a Sequential score |
| Item 42 on the Sequential/Global scale (12 vs 10 items) | Item 42 on Sensing/Intuitive; 11 items per scale | Standard key |
| 44 ILS items repeated for every course | Asked **once per student**, reused for later courses | One consistent profile per student (CogNet found IDs with many different profiles) |
| Raw ILS answers not stored | `ILS_Raw` (44 a/b) stored | Profiles can always be re-scored |
| "Cumulative GPA" (current) | CGPA at the **start of the semester** the course was taken | GPA must be measured before the outcome |
| One opinion slider per course feature (default 50-56 %) | 3 factual frequency statements each, no default | Less anchoring and less influence from the grade received |
| No term, code or section | `Term_Taken`, `Course_Code`, `Instructor_Section`, `Credit_Hours`, `Syllabus_URL` | Same course across offerings separates content from difficulty |
| Missing grade saved as 0.0 | Grade required and validated | No silent zeros |
| Name/ID stored in clear | ID pseudonymised with a private salt | Privacy |
| No consent, no data-quality check | Consent, attention check, time on form, `Is_Real = TRUE`, `Survey_Version` | Ethics and data quality |

## Setup
1. Streamlit secrets (Settings → Secrets on Streamlit Cloud), see `docs/secrets.toml.example`:
   `google_credentials` (service-account JSON as before), `id_salt` (any long random string; **never change it**,
   or returning students get a new code), optional `sheet_name`.
2. Fill in the researcher and ethics placeholders in `CONSENT_TEXT` in `app.py`.
3. The ILS items are the Felder-Soloman Index of Learning Styles: confirm your permission to use them for research
   (NC State University) and cite it in the paper.

## Getting data into CogNet
Download the `responses_v2` tab (File -> Download -> .xlsx or .csv), then:
```
# new survey rows only, in the exact 32-column CogNet_Advisory_Data format
python scripts/export_for_cognet.py CogNet_Advisory_Data.xlsx CogNet_real_v2.csv

# or: add them under your existing dataset (same columns, same order)
python scripts/export_for_cognet.py CogNet_Advisory_Data.xlsx CogNet_combined.csv --append-to CogNet_Advisory_Data.csv

# --extras keeps Term_Taken, Course_Code, Instructor_Section, Credit_Hours ... after the 32 columns
```
* Drops rows without consent, incomplete courses, failed attention checks and duplicate student-course pairs.
* Maps course and university names to the canonical names already in the dataset
  ("Operating Systems" -> "CS301 - Operating Systems", "NUST" -> "National University of Sciences & Technology").
* Fills all flag columns. For v2 rows the causal flags are now observed:
  `Causal_Treatment_Status = observed_student_reported_frequency_items`,
  `PreTreatment_GPA_Status = pre_course_cgpa_reported` (or `first_semester_no_prior_cgpa`),
  `Course_Enrollment_Term_Status = observed_term_reported`, `Causal_Eligibility_Status = eligible | ineligible:<reasons>`.
* First-semester students have no prior CGPA; CogNet drops rows with an empty GPA.

## Existing v1 data
`python scripts/fix_v1_global.py CogNet_Advisory_Data.csv out.csv [--only-real]` sets `Global = 1 - Global` for v1
rows (approximate: item 42 was mis-assigned and raw answers were not stored).

## Tests
`python -m pytest -q tests`
