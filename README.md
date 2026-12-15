# CogNet Advisor v2

Cognitive-graph course recommendation using the Felder-Silverman Learning Style Model (FSLSM),
retrieval-augmented course features, a course knowledge graph (Graph RAG), cross-fitted causal estimation
and LLM-written explanations.

```bash
streamlit run app.py
```

## Data

`data/CogNet_Advisory_Data.csv` is the surveyed learner dataset used in the paper:

- **4,000 enrolments**: 1,000 students × 4 completed courses each.
- **14 variables**: FSLSM scores, prior CGPA, course delivery features (`C_vis`, `C_prac`, `C_struct`), final grade, institution, year, and the `Is_Real` flag.
- **Every row is `Is_Real = TRUE`**; all outcomes are observed final grades for completed courses. No rows are simulated or imputed.
- The de-identified analysis table, the survey export pipeline and the course-feature extraction scripts are released in the companion repository: `https://github.com/C-Think/CogNet_Advisor_Data_tool_Collection`.

Quick integrity check on the committed file:

```bash
python -c "import pandas as pd; d=pd.read_csv('data/CogNet_Advisory_Data.csv'); print(d.shape, d['Student_ID'].nunique(), d['Is_Real'].value_counts().to_dict())"
```

Expected: `(4000, 14) 1000 {True: 4000}`.

## Layout and mapping

| Module | Now | What it does |
|---|---|---|
| Configuration | `cognet/config.py` | API key, model, `DATA_PATH`, graph switches |
| Source detection | `cognet/sources.py` | source tiers and resource lookup |
| FSLSM questions, agent | `cognet/fslsm.py` | 44-item ILS scoring and profile |
| Utility | `cognet/utils.py`, `cognet/rag/ingest.py` | chunk loading |
| RAG preparer | `cognet/rag/preparer.py` + `cognet/rag/hybrid.py` | hybrid BM25+dense+rerank, one query per feature, source verification, evidence + 3-vote scores, graph build |
| Graph drawings | `cognet/viz.py` | NetworkX kept for drawing only |
| Reasoning engine | `cognet/reasoning.py` | topics/modalities come from the course graph; deterministic |
| Graph RAG | `cognet/graph/store.py` | triple store, graph-derived C_*, FSLSM-weighted retrieval |
| Causal analysis | `cognet/causal/advisor.py`, `cognet/causal/analysis.py`, `cognet/dataprep.py` | learned multi-treatment effects, honest ranking, cleaning |
| Cross-validation | `cognet/evaluation.py` | extra baselines, grouped CV, cached |
| PDF report | `cognet/report.py` | impact/uncertainty rows |
| Main | `app.py` | prior GPA, real-only switch, graph evidence panel |

## The graph pictures (static + interactive)

`cognet/viz_graph.py` draws all three graphs in the same knowledge-graph style, in the app and in the PDF:

- **Multi-Course Cognitive Overlay**: Student hub → four FSLSM poles → every course. Course size = learning-style match strength, number = predicted grade, edge label = pole score × course feature, red ring = recommended. Side panel: forest plot of the estimated grade impact with 95% intervals.
- **Comprehensive Cognitive Graph**: Student hub → context and poles → courses → concepts of the recommended course. Node number = attention α, edge label = probability p. Side panel: attention ranking and reasoning trace.
- **Graph RAG**: course hub → topics ring → modalities, assessments. Personalised random walk from the course; FSLSM profile re-weights the edges. Node = visit probability α, edge label = transition probability p, bold = facts retrieved into the LLM prompt.
- **Graph RAG text:** the retrieved facts are inserted into the explanation prompt, so the explanation names concrete topics and delivery modes.
- The interactive view loads vis-network from cdnjs in the browser (not tested in a browser here).

## What is different scientifically

1. **No hand-set weights.** The 0.3/0.2/0.1 "legacy" formula is gone. Course impact is `tau(x)·(C_course − C_average)` with learned `tau`.
2. **Uncertainty drives the recommendation.** Courses are ranked on the lower confidence bound; overlapping intervals are reported as a tie.
3. **The FSLSM matching hypothesis is tested, not assumed** (`CausalAdvisor.matching_tests`).
4. **Terminology:** the quantity is a conditional average effect, shown as "estimated grade impact".

## Results on `data/CogNet_Advisory_Data.csv`

All results use the 4,000 surveyed enrolments (1,000 students × 4 courses). Every split and cross-fitting fold is grouped by student, so no student appears in both training and evaluation.

- **Learning-style interaction** (`Γ`) is jointly significant: permutation test over all 12 coefficients, **p = 0.002**. All three matched pairs are positive and significant: visual × visual (+0.239, p = 1.1×10⁻⁷), practical × sensing (+0.174, p = 1.7×10⁻⁵), structured × global (+0.216, p = 2.0×10⁻¹⁰).
- **Outcome model**: held-out R² **36.2%** on average (range 31.2–41.2% over six student-grouped 80/20 splits), against 24.4% for profile and CGPA alone. The causal course effects add about 12 percentage points in every split.
- **R-score** for course effects: **+0.156** (range +0.095 to +0.204).
- **Policy comparison** (student-held-out replay): CogNet's choices yield higher grades than random selection (+0.035), rule-based FSLSM style matching (+0.036, no better than chance) and a gradient-boosting predictor (+0.008), and match the course-popularity baseline (difference +0.0005, p = 0.81).
- **Explanations**: across 30 test runs, 95.8% of 401 checkable claims were supported and 1.5% contradicted the estimates.

Reproduce:

```bash
python scripts/run_causal_report.py data/CogNet_Advisory_Data.csv
python scripts/causal_evidence.py data/CogNet_Advisory_Data.csv causal_evidence
```

## Tested here vs not tested here

Tested: data cleaning; the causal estimator (recovers known effects in simulation: `tests/test_causal_recovery.py`); graph store, graph features, retrieval; the full analysis → cognitive graph → drawings → PDF path with the LLM and Streamlit stubbed (`scripts/smoke_pipeline.py`); static check for undefined names and import cycles.

NOT tested (needs your environment and API key): the Streamlit UI itself, real LLM calls, `rag/hybrid.py` against real syllabi, triple extraction quality, `Neo4jGraphStore`.

## Tests

```bash
python tests/test_graph_and_data.py
python tests/test_causal_recovery.py
python scripts/smoke_pipeline.py
```

## Causal evidence pack (manuscript-ready)

`python scripts/causal_evidence.py data/CogNet_Advisory_Data.csv causal_evidence` writes `causal_evidence.md` plus CSV tables: design and assumptions, estimates, SEs under repeated records (clustered by course and by Student_ID), overlap diagnostics, hidden-confounder sensitivity, equivalence (TOST) tests, FSLSM matching tests and the similarity analysis, and held-out R-score averaged over 6 splits. Accepts an `Is_Real` / `is_real` column (TRUE/FALSE) and reports real rows only.

## Graphs

Graph RAG (entities, triples, attention, probability) and the cognitive graphs are produced by `cognet/viz_graph.py`; the app shows an entity table, a triples table and a CSV download, and the PDF report carries the Graph RAG and triples pages. Course-style match uses similarity `1 - |student - course|`; the C_struct polarity switch is `STRUCT_POLARITY` in `cognet/causal/match.py`.

## Where course content comes from (source tiers)

Per course, in order: your upload / URL / pasted text (sidebar) -> `data/syllabi/<course>.txt|md|pdf` -> university site -> country PDF -> any PDF -> Wikipedia reference -> LLM-drafted outline -> semantic estimate. Every tier builds the course graph and is labelled in the app and PDF; only provided/library/web sources count as verified.

## Real-student rows

`Is_Real` is detected automatically, case-insensitively. In the surveyed analysis table every row is `Is_Real = TRUE`, so the app's real-only switch shows all 4,000 rows.

## Web search for syllabi (optional keys)

DuckDuckGo scraping is often blocked on shared cloud hosts. For reliable discovery add ONE key in Streamlit Secrets (checked in this order): `TAVILY_API_KEY`, `SERPER_API_KEY`, `BRAVE_API_KEY`, `SERPAPI_API_KEY`. Results are cached on disk, so repeated courses cost no extra queries.
