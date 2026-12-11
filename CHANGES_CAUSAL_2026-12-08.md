# Causal layer changes (2026-12-08)

1. `advisor.py: recommend()` - courses are now compared with a PAIRED difference test, (f1 - f2) . tau with variance
   d' Cov(tau) d, plus syllabus-extraction noise sum_k tau_k^2 (sd1_k^2 + sd2_k^2). The old rule ("do the marginal 95% CIs
   overlap?") ignored that all courses share the same tau, so it almost always fell back to style-fit.
2. `advisor.py: fixed_effects_robustness()` - pooled vs student fixed effects vs student + course fixed effects.
   Added as section 9 of `scripts/causal_evidence.py`.
3. `match.py: set_struct_polarity_from_model()` - the style-fit fallback paired C_struct with SEQUENTIAL learners, but the
   fitted model finds gamma[C_struct x global] = +0.22 (p < 0.001), i.e. the opposite. Polarity now follows the data when
   significant and is shown in the app.
4. `analysis.py` - evidence banner is now correct (effects DETECTED when placebo p < 0.05; the old banner said "cannot rule
   out sizeable effects", which read as uncertainty); p-values print as "< 0.001" instead of "0.00"; the fallback note and
   the LLM prompt no longer hard-code "matching evidence is weak" / "impact is small compared with uncertainty".
5. Feature measurement SD from the 3 RAG votes (range / 1.693, floor 0.03; 0.10 for curated/semantic sources).
6. `tests/test_causal_upgrades.py` - paired test, within-student recovery of a planted zero under unobserved ability,
   polarity sync. (`test_graph_and_data.py::test_dataset_cleaning` was already failing before these changes.)

## Second pass (after Student_50 report)
7. `report.py` - match table row is labelled Global or Sequential to match the polarity actually used (it said
   "Sequential 0.59" while computing the match with Global 0.41).
8. `graph/store.py: retrieve_with_scores()` - COVERS edges all had identical attention (1/n_topics), so retrieval
   returned the first k topics in syllabus order regardless of profile. Edges are now re-ranked by topic-profile fit.
9. `analysis.py` - LLM prompt gets a POLE RULE: it may only credit preferences whose impact part is positive (the
   report praised "your visual preference" while the visual part was -0.049). Lab status also uses graph evidence
   (lab/programming modalities), not only "3+0" credit hours from a drafted outline.

## Third pass (after Student_51 report)
10. Fallback fix: when #1 and #2 are not separated, style fit now chooses only among courses statistically tied with
    the best (`p_vs_best >= 0.05`). Before, the course with the LOWEST impact could win on style fit
    (Theory of Automata +0.0006 over Software Architecture +0.0475). Courses excluded this way are named in the note.

## Fourth pass (after Student_52 report)
11. Tie-break: among statistically tied courses, the model's PERSONALISED impact now breaks the tie when the data support
    learning-style matching (joint p < 0.05, personalised effects selected). The theory heuristic 1 - |student - course|
    is used only when they do not. The two disagreed: Database Systems 'matched' a verbal student on low visual content
    (similarity 0.97), while the fitted model says more visual content RAISES that student's grade (+0.108 per unit).
    Switch back with TIE_BREAK = "style_fit" in cognet/causal/analysis.py. New basis label: "model_tied".
12. Lab wording: unknown credit hours now read "lab component not specified" instead of "without a lab component".

## Fifth pass: report formatting (cognet/report_rl.py, new)
13. The PDF is now built with ReportLab (`reportlab` added to requirements.txt). Text and tables flow across pages,
    every table is left-aligned with wrapped cells, a header row that repeats on each page and zebra striping, and every
    page has a footer "CogNet Advisor Report · student · course · Page X of Y".
14. Complete Graph RAG section for EVERY course that has a graph (it was only the recommended course): source and
    evidence status, graph features with evidence topics, entity counts, the Graph RAG figure, the retrieved facts in
    retrieval-rank order with their profile-fit score, and the COMPLETE triple table (it was cut at 30 rows).
15. Retrieval log section (the RAG pipeline log, colour-coded: green usable, amber curated/drafted, red rejected).
    app.py passes `retrieval_log=list(prep.log)`.
16. Comparison table now shows all three features, 95% CI, style fit and status (recommended / tied / clearly lower);
    logical breakdown shows each feature's contribution; the full reasoning trace is included (it was capped at 45 lines).
17. If ReportLab is missing or fails, `generate_pdf_report` falls back to the old matplotlib report automatically.

## Sixth pass (after Student_54 report)
18. Printed 95% intervals now include syllabus-extraction noise (`impact(..., feature_sd=...)`), the same uncertainty the
    paired ranking test uses. Before, Theory of Automata showed [-0.012, +0.031] vs Computer Networks [+0.046, +0.084]
    (clearly separated) while its status said "tied with best" (paired p = 0.053).
19. Explanation prompt now states the student's actual leanings (e.g. verbal, intuitive, sequential) and forbids calling a
    pole a 'preference' unless the student has it (Student_54 said 'your visual ... preferences' to a verbal student).
20. Truncated topic fragments from mid-word chunk cuts ('transport lay', 'propositional a') are merged into the full topic
    in `sanitize_triples`.
21. Report: headings keep with their content; the triple-table note moved above the table (no near-empty trailing page).

## Seventh pass: global web syllabus search before curated / LLM fallbacks
22. Old behaviour: after the university search failed, ONE web query returned the FIRST PDF it found (usually the same
    programme booklet), and if that was rejected the pipeline went straight to the curated outline, Wikipedia or an
    LLM-drafted outline. Global queries were never reached.
    New tier `_try_global_web`: up to 3 queries (course syllabus PDFs worldwide, country PDFs, .edu course pages),
    lazily (a query is only spent when the previous one's candidates are used up), booklets / prospectuses /
    curricula / catalogues skipped by URL, candidates must mention the course in the URL or title, up to 4 candidates
    downloaded and verified. A success is labelled "International (Foreign URL)" or "Regional" as before.
    Order now: your syllabus -> library -> your university -> GLOBAL web -> curated -> Wikipedia -> LLM draft -> semantic.
    Search cost is bounded by GLOBAL_MAX_QUERIES and the existing SERPAPI_MONTHLY_CAP (default 150); results are cached.

## Eighth pass (after Student_55 report)
23. Textbook check: a PDF with ISBN / preface / 8+ numbered chapters / bibliography / 80+ pages is rejected as a book,
    not a syllabus (Kroese's DSML textbook had become the "Data Science syllabus"; its C_struct = 0.90 drove the
    recommendation).
24. Programme-booklet check now counts DISTINCT course codes and explicit phrases (scheme of studies, roadmap...), and lets
    pages with clear single-syllabus signals (instructor, office hours, grading, week 1...) through. Before, words like
    'semester' or '3+0' made real syllabi (Purdue AI, TAMUT Networks) look like booklets, so they were cut to a fragment
    and skipped the hybrid RAG voting.
25. Global URL filter normalises %20/_/- and skips academic-program, scheme-of-studies, annexure, BS-/MS-<programme>.pdf,
    textbook / lecture-notes URLs (3 of 4 Data Science tries were wasted on these).

## Ninth pass (after Student_56 report)
26. Verifier (`rag/hybrid.py: verify_source`) judged "is this the syllabus of <course> AT <your university>?" and
    accepted only on that, so genuine syllabi from other universities were rejected (Student_56: four real Software
    Engineering syllabi - William & Mary, UMass, Arizona, TAMU-SA - and a TAMU-Commerce automata syllabus, all rejected for
    a Bahria student; the run fell back to curated outlines). It now asks whether the document is a syllabus of THIS
    SUBJECT at any institution (textbooks, programme booklets and other subjects still rejected), records
    university_match for information only, and sees the document's first page (course title / code).
27. The retrieval log now says WHY a source was rejected (verifier reason and course-match score).

## Tenth pass (after Student_57 report; v9 verifier fix confirmed: all three Bahria courses got real syllabi)
28. Topic cleaning in `sanitize_triples`: schedule-table placeholders ('chapter 10', 'week 3', 'lecture 4') are dropped,
    leading numbering is stripped ('4: regular expressions' -> 'regular expressions'), Unicode hyphens normalised, and
    spelling variants merged ('software life cycle' = 'software lifecycle', 'requirements analysis' = 'requirement
    analysis'). ASSESSED_BY targets are typed Assessment.

## Eleventh pass: questionnaire scoring aligned with survey v2
29. `cognet/fslsm.py` had the same two scoring errors as data-collection survey v1: option (a) of the Sequential/Global
    items (the SEQUENTIAL answer in the Felder-Soloman key) was scored towards "global", and item 42 (a Sensing/Intuitive
    item) was on the Sequential/Global scale (12 vs 10 items). Item dimensions are now derived from the standard key and
    Global = 1 - (SEQ_GLO + 11) / 22. `tests/test_fslsm_scoring.py` checks that the quiz reproduces a real survey-v2
    record exactly.
    DATA: before combining v1 data with v2 survey data, run the survey repo's `scripts/fix_v1_global.py` on the v1 rows,
    otherwise the two parts of the dataset use opposite meanings of Global.

## Twelfth pass (after Student_60 report)
30. University search no longer returns degree-programme pages as a course syllabus: `_is_degree_url` rejects URLs like
    .../bs-artificial-intelligence/, .../academic-programs/..., bare home pages, and the search moves on to the next
    result. HTML pages at such URLs are treated as programme pages (course section used, or skipped). Student_60: the
    SZABIST BS-AI degree page had become the "Artificial Intelligence" syllabus (features 0.20/0.10/0.20, impact -0.1255).
31. Course-policy text is no longer turned into topics ('generative ai policy', 'ai brainstorming', 'citation
    assistance', 'grammar and style checking', 'academic integrity', 'office hours' ...). Real content such as
    'policies and ethics' is kept.
32. DATA: with the v11 quiz fix live, the dataset's Global column must be corrected too (see
    CogNet_Advisory_Data_globalfixed.csv, delivered separately). On the corrected data gamma[C_struct x global] = -0.219
    (p < 0.001): structured courses help SEQUENTIAL learners, as FSLSM theory predicts; the app's polarity follows.

## Thirteenth pass: lean data
33. data/CogNet_Advisory_Data.csv reduced to the 14 columns the code reads (Student_ID, Course_Taken, Visual, Sensing,
    Active, Global, GPA, C_vis, C_prac, C_struct, Final_Grade, University, Year, Is_Real). Is_Real = FALSE for all
    4,000 rows: they are simulated (no profile lies on the 1/22 grid a 44-item ILS produces). The app then uses all
    rows and says so; once real survey rows (Is_Real = TRUE) are appended, the "real rows only" option appears.
    Point 32 (Global correction) is WITHDRAWN: the dataset was never scored by the old survey tool.

## Fourteenth pass: honest held-out metrics
34. Held-out R² and R-score are now the MEAN over 6 random student-level splits, with min-max range, in the app
    (metric + caption) and in the PDF report. On the simulated data: R² 34.8% (29.4-41.3%), R-score +0.155
    (+0.095 to +0.207). The single split shown before (seed 0: 41.3% / +0.207) was the best of the six.
    First analysis after a restart takes about a minute longer (6 extra fits); the result is cached.

## Fifteenth pass: better outcome model, fixed split shown with the mean
35. The outcome nuisance learner (E[grade | profile, GPA]) is chosen by student-grouped 3-fold CV between ridge
    regression and gradient boosting (`select_outcome_learner`). On the simulated data ridge wins: held-out R² mean
    rises from 34.8% to 36.2% (range 31.2-41.2%); causal estimates are unchanged (beta 0.141/0.138/0.129,
    gamma[C_struct x global] 0.216). Adding university and year as controls lowered R² (35.0%) and was not adopted.
36. The app and report headline the FIXED test split (seed 0, the app's original split): R² 41.2%, R-score +0.204,
    with the 6-split mean and range shown next to it. Report the mean and range in the paper as the main figure.

## Sixteenth pass (after Student_62 report)
37. Long PDFs (30+ pages) are course files or lecture notes, not syllabi. Only their first 12 pages are used (with
    their own small search index, so the 3-vote scoring still runs) and only if those pages read like a syllabus;
    otherwise the PDF is skipped. URLs containing 'coursefile', 'course file', 'question bank' or 'lab manual' are
    skipped in the global search. Student_62: a 100+ page VJIT 'Computer-Networks-Coursefile' gave Computer Networks
    a practical score of 0.05 and made it "clearly lower" (-0.0845).

## Seventeenth pass: FINAL (after Student_63 report)
38. Global search skips commercial training and document-sharing sites (bootcamps, Udemy, Coursera, Scribd, Studocu,
    ...) and tries university hosts (*.edu, *.edu.xx, *.ac.xx, hosts naming a university/college/institute) before any
    other host. The verifier also rejects commercial bootcamp / training-company courses. Student_63: a Noble Desktop
    "Python Data Science and Machine Learning Bootcamp" outline had become the Data Science syllabus.
39. tests/test_graph_and_data.py::test_dataset_cleaning rewritten: it expected header rows in the old 5,000-row raw
    file; it now checks the same cleaning on a deliberately messy copy. Full suite: 54 passed.

## 2026-12-10 — paper evaluations
40. `cognet/policy_eval.py` + `scripts/run_policy_eval.py`: policy comparison by full-information replay
    (student-held-out, 5-fold GroupKFold). Every candidate course's grade is observed, so the value of each policy's
    choice is an observed grade (no imputation, no propensity weights). Baselines: random, popularity,
    rule-based FSLSM style matching, gradient-boosting predictor; oracle upper bound; paired bootstrap CIs.
    Writes results/policy_*.csv.
41. `cognet/faithfulness.py`: deterministic claim-level check of the LLM explanation (numbers, recommended course,
    stated preferences, feature direction, course content vs graph facts). Runs after every explanation, shown as a
    new section in the PDF report, and logged to logs/faithfulness.jsonl for the aggregate table.
42. tests/test_policy_and_faithfulness.py (3 tests). Suite: 57 passed.
43. (Student_65) graph/store.py neighborhood(): a topic shared by two courses no longer pulls the OTHER course's
    COVERS edge into this course's graph ("data science covers large language models" appeared in the AI graph;
    entity count showed Course 2).
44. (Student_65) faithfulness.py: sentences that only say something is missing/should be checked make no content
    claim; a delivery-mode word shared with a graph fact ('project-based' vs 'delivered via project') counts as
    support. Previously both were counted as "not found", understating faithfulness. Suite: 59 passed.
45. Report comparison table: status now carries the paired p against the best course ("tied with best (p = 0.104)"),
    with a note on why a similar impact can still be "clearly lower" (narrower interval).
46. Report Graph RAG section: cross-check note when graph-derived and LLM-vote features differ by > 0.30.
47. Topic-name merging: 'data scientist skill sets' == 'data science skill sets', 'networking' == 'network(s)'.
48. App: "Year of study" (1st-4th year, Graduate) replaces the calendar-year box; report label follows.
49. App: "Download faithfulness log" button (Streamlit Cloud wipes the disk on restart);
    run_policy_eval.py --faith-log=PATH reads a downloaded log.
50. Neo4j store: same cross-course edge filter as the in-memory store.
    End-to-end check (stubbed LLM, real causal model, real graph store, real PDF): passes. Suite: 60 passed.
51. (Student_66) Search: links that are not http(s) (the bing backend's relative '/go/v1/...' redirects) are dropped,
    so they no longer use up the 4 global-search tries. SerpApi: 25 s timeout and one retry (a single ReadTimeout
    sent a whole course to the generic outline). When global search finds nothing, the log now says why
    (results / about another course / booklets / non-academic).
52. (Student_66) Graph: a TOPIC named like a delivery mode ('visualization', 'programming') becomes
    'visualization (topic)' instead of sharing the Modality node; self-loops are never stored.
    Suite: 62 passed; end-to-end check passes.
