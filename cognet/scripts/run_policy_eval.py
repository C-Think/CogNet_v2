"""Paper tables: (1) policy comparison by full-information replay, (2) explanation faithfulness summary.
   python scripts/run_policy_eval.py [data.csv] [--real-only]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from cognet.dataprep import load_and_clean, real_only
from cognet.policy_eval import replay_evaluation
from cognet.faithfulness import LOG_PATH as _DEFAULT_LOG

pd.set_option("display.width", 160); pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
# --faith-log=PATH : use a log downloaded from the app (Streamlit Cloud wipes its disk on restart)
LOG_PATH = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--faith-log=")), _DEFAULT_LOG)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = args[0] if args else "data/CogNet_Advisory_Data.csv"
df, diag = load_and_clean(path)
if "--real-only" in sys.argv:
    df = real_only(df)
_r = df["is_real"].astype(str).str.lower().isin(["true", "1", "yes"]) if "is_real" in df.columns else None
label = ("REAL rows" if "--real-only" in sys.argv else
         "simulated rows" if _r is not None and not _r.any() else "all rows (real + simulated)")
res = replay_evaluation(df)
print(f"== Policy comparison ({label}; {res['n_students']} held-out students, "
      f"{res['mean_candidates']:.1f} candidate courses each, 5-fold by student) ==")
print(res["summary"].to_string(index=False))
print("\n== CogNet minus baseline, mean grade of chosen course (paired bootstrap 95% CI) ==")
print(res["paired_differences"].to_string(index=False))
os.makedirs("results", exist_ok=True)
res["summary"].to_csv("results/policy_summary.csv", index=False)
res["paired_differences"].to_csv("results/policy_differences.csv", index=False)
res["per_student"].to_csv("results/policy_per_student.csv", index=False)

if os.path.exists(LOG_PATH):
    rows = [json.loads(l) for l in open(LOG_PATH, encoding="utf-8") if l.strip()]
    if rows:
        f = pd.DataFrame(rows)
        print(f"\n== Explanation faithfulness ({len(f)} logged explanations, {LOG_PATH}) ==")
        agg = f.groupby("source")[["n_claims", "supported", "contradicted", "not_found"]].sum()
        agg["faithfulness"] = agg["supported"] / agg["n_claims"].clip(lower=1)
        agg["explanations"] = f.groupby("source").size()
        print(agg.to_string())
        agg.to_csv("results/faithfulness_summary.csv")
else:
    print(f"\n(no faithfulness log yet at {LOG_PATH}: generate some reports in the app first)")
