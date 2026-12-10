"""Policy comparison: does following CogNet's recommendation lead to higher grades than simpler rules?

Design (full-information replay, student-held-out)
  * Each student in the data took several courses and we observe the grade for EVERY one of them. So for each
    held-out student, the candidate set is the courses they actually took, and the value of any policy's choice
    is the observed grade of that course. No outcome is imputed and no propensity weighting is needed, which is
    why this is an unbiased off-policy comparison within the observed candidate sets.
  * Models are trained on other students only (GroupKFold by student), so no student is in both train and test.
  * Students with fewer than 2 observed courses are skipped (there is no choice to evaluate).

Policies
  random        expected value of picking uniformly at random (computed exactly, not sampled)
  popularity    course with the highest mean grade in the training students
  style_match   rule-based FSLSM matching (common in the adaptive-learning literature), no learning from grades
  predictive_ml gradient boosting on profile + GPA + course features (accurate predictor, no causal structure)
  cognet        CausalAdvisor.recommend(): highest predicted grade impact (DML, profile-dependent effects)
  oracle        best observed course (upper bound)

Metrics per policy: mean grade of the chosen course, regret = oracle - chosen, hit@1 = chose the best course.
Paired bootstrap (over students) gives a 95% CI for CogNet minus each baseline.
"""
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from cognet.causal.advisor import CausalAdvisor, T_COLS, X_COLS

ML_FEATURES = X_COLS + ["prior_gpa"] + T_COLS
POLICIES = ["random", "popularity", "style_match", "predictive_ml", "cognet", "oracle"]


def style_match_score(row) -> float:
    """1 - mean absolute mismatch between student poles and course delivery:
    visual <-> C_vis, sensing & active <-> C_prac (concrete, hands-on), sequential (1 - global) <-> C_struct."""
    pairs = [(row["visual"], row["C_vis"]), (row["sensing"], row["C_prac"]),
             (row["active"], row["C_prac"]), (1.0 - row["global"], row["C_struct"])]
    return 1.0 - float(np.mean([abs(a - b) for a, b in pairs]))


def _choose(scores: np.ndarray) -> int:
    return int(np.argmax(scores))      # ties -> first; ties are measure-zero for continuous scores


def replay_evaluation(df: pd.DataFrame, n_splits: int = 5, seed: int = 0, n_boot: int = 2000,
                      n_estimators: int = 100) -> Dict:
    df = df.reset_index(drop=True)
    groups = df["group_id"].to_numpy() if "group_id" in df.columns else df["Student_ID"].to_numpy()
    rows: List[Dict] = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(df, groups=groups)):
        train, test = df.iloc[tr], df.iloc[te]
        model = CausalAdvisor(seed=seed, n_estimators=n_estimators).fit(train)
        ml = HistGradientBoostingRegressor(random_state=seed).fit(train[ML_FEATURES], train["final_grade"])
        pop = train.groupby("course_taken")["final_grade"].mean()
        pop_default = float(train["final_grade"].mean())
        test_groups = groups[te]
        for g in pd.unique(test_groups):
            s = test[test_groups == g]
            if len(s) < 2:
                continue
            y = s["final_grade"].to_numpy(float)
            r0 = s.iloc[0]
            profile = {c: float(r0[c]) for c in X_COLS}
            # course names may repeat within a student (retake); keep rows distinct by position
            feats = {f"{i}::{c}": {t: float(s.iloc[i][t]) for t in T_COLS}
                     for i, c in enumerate(s["course_taken"])}
            ranked, _ = model.recommend(profile, feats)
            cog_idx = int(str(ranked.loc[0, "course"]).split("::", 1)[0])
            choice = {
                "popularity": _choose(np.array([pop.get(c, pop_default) for c in s["course_taken"]])),
                "style_match": _choose(np.array([style_match_score(r) for _, r in s.iterrows()])),
                "predictive_ml": _choose(ml.predict(s[ML_FEATURES])),
                "cognet": cog_idx,
                "oracle": int(np.argmax(y)),
            }
            best = float(y.max())
            rec = {"student": g, "fold": fold, "k": len(s), "best": best,
                   "random": float(y.mean()), "random_hit": float(np.mean(y == best))}
            for p, i in choice.items():
                rec[p] = float(y[i])
                rec[f"{p}_hit"] = float(y[i] == best)
            rows.append(rec)
    per = pd.DataFrame(rows)
    if per.empty:
        raise ValueError("No student has 2 or more observed courses; replay evaluation needs a choice set.")

    summary = []
    for p in POLICIES:
        summary.append({"policy": p, "mean_grade": per[p].mean(), "regret": (per["best"] - per[p]).mean(),
                        "hit_at_1": per[f"{p}_hit"].mean()})
    summary = pd.DataFrame(summary)

    rng = np.random.default_rng(seed)
    n = len(per)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = []
    for p in ["random", "popularity", "style_match", "predictive_ml"]:
        d = (per["cognet"] - per[p]).to_numpy()
        boots = d[idx].mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        diffs.append({"comparison": f"cognet - {p}", "mean_diff": float(d.mean()), "ci_low": float(lo),
                      "ci_high": float(hi), "p_two_sided": float(min(1.0, 2 * min((boots <= 0).mean(),
                                                                                  (boots >= 0).mean())))})
    return {"summary": summary, "paired_differences": pd.DataFrame(diffs), "per_student": per,
            "n_students": n, "mean_candidates": float(per["k"].mean())}
