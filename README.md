# CogNet Advisor v2

Cognitive-graph course recommendation using the Felder-Silverman Learning Style Model (FSLSM),
retrieval-augmented course features, a course knowledge graph (Graph RAG), cross-fitted causal estimation
and LLM-written explanations. Restructured from the working code of 2 December; the original section
numbers are kept so you can trace every function.

```
streamlit run app.py
```

## Layout and mapping from the 2 Dec single file

| Original section | Now | What changed |
|---|---|---|
| 2 API key, model, password | `cognet/config.py` | + `DATA_PATH`, graph switches |
| 2.5 source detection, resources | `cognet/sources.py` | unchanged |
| 3 + 6 FSLSM questions, agent | `cognet/fslsm.py` | unchanged |
| 4 utility | `cognet/utils.py`, `cognet/rag/ingest.py` | `load_chunks()` added |
| 5 RAG preparer | `cognet/rag/preparer.py` + `cognet/rag/hybrid.py` | hybrid BM25+dense+rerank, one query per feature, source verification, evidence + 3-vote scores, graph build |
| 7 + 9 graph drawings | `cognet/viz.py` | NetworkX kept for drawing only |
| 8 reasoning engine | `cognet/reasoning.py` | topics/modalities come from the course graph; random noise removed (deterministic) |
| (new) Graph RAG | `cognet/graph/store.py` | triple store, graph-derived C_*, FSLSM-weighted retrieval |
| 10 causal analysis | `cognet/causal/advisor.py`, `cognet/causal/analysis.py`, `cognet/dataprep.py` | learned multi-treatment effects, honest ranking, cleaning |
| 11 cross-validation | `cognet/evaluation.py` | extra baselines, grouped CV, cached |
| 12 PDF report | `cognet/report.py` | new impact/uncertainty rows |
| 13 main | `app.py` | prior GPA, real-only switch, graph evidence panel |

## The graph pictures (static + interactive)
`cognet/viz_graph.py` draws all three graphs in the same knowledge-graph style (flat coloured nodes, big labels, hub-and-spoke layout,
relation + probability written along the edges, attention number inside each node), in the app (static / interactive tabs) and in the PDF:
- **Multi-Course Cognitive Overlay** (PDF page 4): Student hub → four FSLSM poles → every course. Course size = learning-style match strength, number in a course = predicted grade, edge label = pole score × course feature, red ring = recommended, edge colour = source type (regional / international / semantic). Side panel: forest plot of the estimated grade impact with 95% intervals.
- **Comprehensive Cognitive Graph** (PDF page 5): Student hub → context and poles → courses → concepts of the recommended course. Node size / number = attention α after propagation, edge width / label = probability p. Side panel: attention ranking and reasoning trace.
- **Graph RAG** (app section + optional PDF page 6): course hub → topics ring → modalities, assessments. The retriever is a personalised random walk from the course; the FSLSM profile re-weights the edges. Node = visit probability α, edge label = transition probability p, bold = facts retrieved into the LLM prompt. Side panels: profile bars, features computed from the graph (with evidence topics), retrieved facts with p and flow.
- **Graph RAG text:** the same retrieved facts are inserted into the explanation prompt, so the written explanation names concrete topics and delivery modes from the course graph.
- Relation names and node types are kept through the reasoning steps (before, every edge was relabelled "reasoned"). Constant `offers_course` links (p = 0.50) are hidden in the picture and kept in the tooltips.
- The interactive view loads vis-network from cdnjs in the browser (not tested in a browser here).

## About the R-score (what was improved, what was not)
- **Improved, legitimately:** the grade model now uses gradient boosting; held-out R² of the grade model is about 6.7% (was about 5.3-5.6% with random forest, 4.7% linear), averaged over four random splits.
- **Overfitting removed:** cross-validation chooses whether course effects are personalised by learning style. It chooses "no" for this dataset, which removes the noise that made some held-out R-scores negative.
- **Unchanged, honestly:** the course-feature R-score stays at about 0.000 (range ±0.004 across splits). That is what the data says. No data were edited or generated to move it.
- **Sensitivity analysis:** `CausalAdvisor.mismatch_tests()` tests matching as similarity (profile − course feature)². Result: visual null, sensing opposite to the hypothesis, global weakly supportive (not significant after Bonferroni). Report it next to the interaction tests, not instead of them.
- **Data changes that are legitimate:** tagging non-real rows (`is_real`) and reporting all-rows and real-only side by side; dropping duplicate / batch-ID rows only if you justify it on data-quality grounds in advance and report both versions. Selecting rows because they raise the R-score is not legitimate.

## What is different scientifically
1. **No hand-set weights.** The 0.3/0.2/0.1 "legacy" formula is gone. Baseline grade comes from the fitted outcome model; course impact is `tau(x)·(C_course − C_average)` with learned `tau`.
2. **Uncertainty drives the recommendation.** Courses are ranked on the lower confidence bound. If intervals overlap, the app says the data do not separate the courses and falls back to FSLSM alignment (a theory-based criterion), instead of presenting a tiny ITE as decisive.
3. **The FSLSM matching hypothesis is tested, not assumed** (`CausalAdvisor.matching_tests`).
4. **Terminology:** the quantity is a conditional average effect, shown as "estimated grade impact".

## Results on `data/CogNet_Advisory_Data.csv` (all rows, n = 4,995)
- Average effect of +1.0 on a course feature: visual +0.007 (p = .46), practical −0.023 (p = .007), structured −0.023 (p = .005).
- FSLSM matching hypothesis not supported: no detectable effect modification (joint permutation test p = .57; cluster-robust SEs by course are the same as HC3).
- The grade model explains about 5.6% of grade variation on held-out students; the course features add ≈ 0 (R-score 0.000). Prior GPA and the FSLSM scores themselves carry the signal.
- **What is ruled out (TOST, δ = 0.10 per +1.0 feature):** all three average effects and all three matching interactions are inside ±0.10, i.e. a 0.2 difference in course style changes the expected grade by less than 0.02.
- Adding degree, level, university, year or course identity does not raise held-out R² (5.2% either way), so there is no free signal in the other columns.
- Course-level view (course-average `C_*`, 42 courses with ≥10 rows, clustered by course): all effects insignificant with wide intervals; this is a power limit.
- Reproduce: `python scripts/run_causal_report.py data/CogNet_Advisory_Data.csv`

## How to present the null result (no new data needed)
1. State it as a bounded finding, not "no effect": "With n = 4,995, course-content effects larger than ±0.02 grade units per 0.2 difference in style, and learning-style matching effects of that size, are ruled out."
2. Separate three claims: (a) grades depend on prior GPA and learning-style scores (small R²); (b) course content style does not add detectable grade effects; (c) the advisor therefore reports course impacts with intervals and only ranks on them when they separate.
3. Limitations: one institution supplies >50% of rows; unknown real/synthetic mix until `is_real` is filled; `C_*` vary within courses in the data; final grade is a weak proxy for learning gain.
4. Future work (needs data): satisfaction or learning-gain outcomes, 30-50 courses with clearly different teaching styles, course-level syllabus scoring.
5. If you can tag the ~20% non-real rows, add `is_real`; report all-rows and real-only side by side. That is the cheapest strengthening step.

## Tested here vs not tested here
Tested: data cleaning; the causal estimator (recovers known effects in simulation, does not overclaim in a null world: `tests/test_causal_recovery.py`); graph store, graph features, retrieval; the full analysis → cognitive graph → drawings → PDF path with the LLM and Streamlit stubbed (`scripts/smoke_pipeline.py`); static check for undefined names and import cycles.

NOT tested (needs your environment and API key): the Streamlit UI itself, real LLM calls, `rag/hybrid.py` against real syllabi (reranker download, BM25), triple extraction quality, `Neo4jGraphStore`. Treat those as first-run checks.

## Before the final thesis experiments
1. Add an `is_real` (True/False) column to the CSV; the report then prints all-rows and real-only results, and the app has a real-only switch.
2. Decide what `C_vis / C_prac / C_struct` mean in the dataset. They vary mostly within a course, while the app produces one value per course from a syllabus.
3. Graph-derived `C_*` need quantile calibration against the dataset (`graph.store.calibrate_to_dataset`) over many courses. In the app the LLM-evidence features feed the causal model; graph features are shown as supporting evidence.
4. Hand-label ~50 syllabi to measure feature error (MAE, Spearman) and retrieval recall@k for the ablation: current → +hybrid RAG → +graph → +new causal module.
5. Wire `Neo4jGraphStore` in if you want a persistent graph across students.

## Tests
```
python tests/test_graph_and_data.py
python tests/test_causal_recovery.py
python scripts/smoke_pipeline.py
```

## Causal evidence pack (manuscript-ready)
`python scripts/causal_evidence.py data/CogNet_Advisory_Data.csv causal_evidence` writes `causal_evidence.md` plus CSV tables:
design and assumptions, estimates, SEs under repeated records (clustered by course and by Student_ID), overlap diagnostics,
hidden-confounder sensitivity (Cinelli-Hazlett robustness values benchmarked on prior GPA), equivalence (TOST) tests,
FSLSM matching tests and the similarity (mismatch) analysis, and held-out R-score averaged over 6 splits.
Accepts an `Is_Real` / `is_real` column (TRUE/FALSE) and reports real rows only.

## Graphs
Graph RAG (entities, triples, attention, probability) and the cognitive graphs are produced by `cognet/viz_graph.py`;
the app shows an entity table, a triples table and a CSV download, and the PDF report carries the Graph RAG and triples pages.
Course-style match uses similarity (1 - |student - course|); the C_struct polarity switch is `STRUCT_POLARITY` in `cognet/causal/match.py`.

## Where course content comes from (source tiers)
Per course, in order: your upload / URL / pasted text (sidebar) -> `data/syllabi/<course>.txt|md|pdf` -> university site ->
country PDF -> any PDF -> Wikipedia reference -> LLM-drafted outline -> semantic estimate. Web search is often blocked on cloud
hosts, so it fails fast (two failed searches switch it off for the run). Every tier builds the course graph (rule-based topic
backbone + LLM triples + keyword evidence) and is labelled in the app and PDF; only provided/library/web sources count as verified.

## Real-student rows
`Is_Real` / `is_real` (TRUE/FALSE) is detected automatically, case-insensitively. The sidebar checkbox appears only when the column
exists and separates rows; otherwise all rows are used and the app says so.

## Web search for syllabi (optional keys)
DuckDuckGo scraping is often blocked on shared cloud hosts. For reliable discovery add ONE key in Streamlit
Settings -> Secrets (checked in this order): `TAVILY_API_KEY`, `SERPER_API_KEY`, `BRAVE_API_KEY`.
Results are cached on disk, so repeated courses cost no extra queries. Without a key the app falls back to
DuckDuckGo, then the syllabus library, Wikipedia, and a labelled LLM-drafted outline.
`SERPAPI_API_KEY` is also supported (free plan: 250/month). The app counts its own SerpApi calls per month and stops
at `SERPAPI_MONTHLY_CAP` (default 150) so the quota is not used up by accident.
