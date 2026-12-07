"""Run the upgraded causal analysis and print thesis-ready tables.
   python scripts/run_causal_report.py data/CogNet_Advisory_Data.csv"""
import sys
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cognet.dataprep import load_and_clean, real_only
from cognet.causal.advisor import CausalAdvisor, train_test_report

pd.set_option("display.width", 160); pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
path = sys.argv[1] if len(sys.argv) > 1 else "data/CogNet_Advisory_Data.csv"
df, diag = load_and_clean(path)
sets = {"ALL rows": df}
if diag["is_real_available"]:
    sets["REAL-only rows"] = real_only(df)

for label, d in sets.items():
    print("\n" + "=" * 20, label, f"(n={len(d)})", "=" * 20)
    m = CausalAdvisor().fit(d)
    print("\n-- coefficients (HC3 robust) --"); print(m.coef_table())
    print("\n-- FSLSM matching-hypothesis tests --"); print(m.matching_tests().to_string(index=False))
    print("\n-- placebo / permutation refutation --"); print(m.permutation_refutation())
    mc = CausalAdvisor().fit(d, cluster_col="course_taken")
    print("\n-- SE sensitivity: cluster-robust by course (G=%d) vs HC3, average effects --" % mc.n_clusters_)
    print(pd.DataFrame({"se_HC3": m.coef_table().se[:3], "se_cluster": mc.coef_table().se[:3]}))
    print(f"\n-- what the data RULES OUT (TOST, delta = 0.10 grade units per +1.0 feature; HC3 robust SEs) --")
    print(m.equivalence_tests().to_string(index=False))
    ho = train_test_report(d)
    print("\n-- held-out (20%) --")
    print({k: round(v, 4) for k, v in ho.items() if k.startswith("R")}, "n_test =", ho["n_test"])
    print(ho["calibration"].to_string(index=False))
    print("\n-- example: average student, effect of +1.0 on each feature --")
    print(m.tau(m.xbar_))
