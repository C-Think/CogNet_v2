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
