"""One-command causal evidence pack for the manuscript.
   python scripts/causal_evidence.py data/CogNet_Advisory_Data.csv [outdir]
Writes CSV tables + causal_evidence.md (assumptions, estimates, robustness) for the REAL rows (is_real) if tagged."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cognet.dataprep import load_and_clean, real_only
from cognet.causal.advisor import CausalAdvisor, train_test_report, fixed_effects_robustness

path = sys.argv[1] if len(sys.argv) > 1 else "data/CogNet_Advisory_Data.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "causal_evidence"
os.makedirs(out, exist_ok=True)
raw = pd.read_csv(path, low_memory=False)
raw = raw.rename(columns={c: "is_real" for c in raw.columns if c.lower() == "is_real"})
raw = raw.loc[:, ~raw.columns.astype(str).str.startswith("Unnamed")]
if "is_real" in raw.columns:
    raw["is_real"] = raw["is_real"].astype(str).str.upper().map({"TRUE": True, "FALSE": False, "1": True, "0": False})
tmp = os.path.join(out, "_clean_input.csv"); raw.to_csv(tmp, index=False)
df, diag = load_and_clean(tmp); os.remove(tmp)
d = real_only(df)
fmt = lambda t: t.to_markdown(index=False, floatfmt=".4f") if hasattr(t, "to_markdown") else t.to_string(index=False)
try:
    import tabulate  # noqa
except Exception:
    fmt = lambda t: "```\n" + t.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n```"

m = CausalAdvisor().fit(d)
mc = CausalAdvisor().fit(d, cluster_col="course_taken")
ms = CausalAdvisor().fit(d, cluster_col="group_id")
coef = m.coef_table().reset_index().rename(columns={"index": "term"})
se = pd.DataFrame({"term": coef.term, "se_HC3": coef.se.values,
                   f"se_cluster_course(G={mc.n_clusters_})": mc.coef_table().se.values,
                   f"se_cluster_studentID(G={ms.n_clusters_})": ms.coef_table().se.values})
tabs = {"01_estimates": coef, "02_se_repeated_records": se, "03_matching_tests": m.matching_tests(),
        "04_equivalence": m.equivalence_tests(), "05_sensitivity_confounding": m.sensitivity_analysis(),
        "06_overlap": m.overlap_diagnostics(), "07_mismatch_similarity": m.mismatch_tests(), "09_fixed_effects": fixed_effects_robustness(d)}
for k, t in tabs.items():
    t.to_csv(os.path.join(out, k + ".csv"), index=False)
ref = m.permutation_refutation(); mod = m.modification_permutation_test()
rs = [train_test_report(d, seed=s) for s in range(6)]
rsc = np.array([r["R_score_vs_zero_effect"] for r in rs]); r2 = np.array([r["R2_outcome_profile_only"] for r in rs])
sens = tabs["05_sensitivity_confounding"]; ov = tabs["06_overlap"]
col = [c for c in sens.columns if c.startswith("rv_hide")][0]
md = f"""# Causal evidence pack (n = {len(d)} rows, {d.course_taken.nunique()} courses, {d.group_id.nunique()} Student_ID values)

## 1. Design and assumptions (answers the expert comments on causal suitability)
| Item | Definition in this study |
|---|---|
| Treatments T | Course features C_vis, C_prac, C_struct (student-rated, 0-1) |
| Outcome Y | Final grade (0-1) |
| Observed confounders W | Prior GPA; FSLSM profile (also effect modifiers X) |
| Estimator | Cross-fitted (5-fold) partially linear DML, gradient-boosting outcome model, random-forest treatment model, HC3 SEs |
| Unconfoundedness | Y(t) independent of T given (X, W). Probed in section 5 (hidden-confounder strength) and section 4 (overlap) |
| Overlap | Treatments are not determined by covariates: R2(T given covariates) = {', '.join(f'{r.treatment} {r.R2_treatment_given_covariates:.3f}' for r in ov.itertuples())} |
| Repeated records | {int(diag['rows_in_batch_ids'])} rows sit under batch-like Student_IDs; SEs re-estimated clustered by course and by Student_ID (section 3) |
| Missing / invalid rows | {diag['nan_rows_dropped']} dropped for missing values, {diag['header_rows_dropped']} stray header rows, {diag['duplicates_dropped']} duplicates |

## 2. Average effects and effect modification (per +1.0 of the feature)
{fmt(tabs['01_estimates'])}

## 3. Robustness of inference to repeated records
{fmt(tabs['02_se_repeated_records'])}

## 4. Overlap
{fmt(tabs['06_overlap'])}

## 5. Hidden-confounder sensitivity (Cinelli-Hazlett form)
`{col}` is the partial R2 a hidden confounder must have with BOTH treatment and outcome to shift an estimate by 0.10 grade units.
Prior GPA, the strongest observed confounder, has partial R2 = {sens.gpa_partial_r2_outcome.iloc[0]:.4f} with the outcome.
{fmt(sens)}

## 6. What the data rules out (TOST, delta = 0.10 grade units per +1.0)
{fmt(tabs['04_equivalence'])}

## 7. Does FSLSM matching help? (hypothesis tests)
{fmt(tabs['03_matching_tests'])}
Joint interaction test (permutation): p = {mod['p']:.3f}. Placebo (shuffled treatment) p = {ref['perm_p']:.3f}.
Similarity (mismatch) sensitivity analysis:
{fmt(tabs['07_mismatch_similarity'])}

## 8. Held-out predictive check (6 random 80/20 splits)
Grade model R2 (profile only): mean {r2.mean():.3f} (range {r2.min():.3f} to {r2.max():.3f}).
R-score vs zero effect: mean {rsc.mean():.4f} (range {rsc.min():.4f} to {rsc.max():.4f}).

## 9. Design-based robustness: within-student and course fixed effects
Each student contributes several courses, so a student can be compared with themself. Student fixed effects remove all
stable student traits (ability, motivation, GPA, the profile), observed or not; course fixed effects also remove course
difficulty. An estimate that survives both is not explained by who the student is or by which course it is.
{fmt(tabs['09_fixed_effects'])}
"""
open(os.path.join(out, "causal_evidence.md"), "w").write(md)
print("wrote", out)
