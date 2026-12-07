"""Cross-validation with baselines (replaces SECTION 11).

New vs the 2 Dec version
  * 'Double ML' row = the cross-fitted multi-treatment model used by the app (no EconML needed)
  * extra comparators: train-mean baseline and a profile+GPA-only Ridge, so the reader can see how
    much the COURSE features add over knowing the student alone
  * optional grouped CV (group_col) as a leakage sensitivity check for batch-style Student_IDs
"""
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

from cognet.causal.advisor import CausalAdvisor

FEATURES = ["visual", "sensing", "active", "global", "prior_gpa", "C_vis", "C_prac", "C_struct"]
PROFILE_ONLY = ["visual", "sensing", "active", "global", "prior_gpa"]


def _score(store, y, p):
    store["rmse"].append(float(np.sqrt(mean_squared_error(y, p))))
    store["mae"].append(float(mean_absolute_error(y, p)))
    store["r2"].append(float(r2_score(y, p)))


def run_cross_validation_with_baselines(df: pd.DataFrame, n_splits: int = 5,
                                        group_col: Optional[str] = None) -> pd.DataFrame:
    X, y = df[FEATURES].values, df["final_grade"].values
    names = ["Train-mean baseline", "Ridge (profile + GPA only)", "Linear Regression",
             "Ridge Regression", "Random Forest", "Gradient Boosting (all features)",
             "Causal DML (cross-fitted)"]
    res = {n: {"rmse": [], "mae": [], "r2": []} for n in names}
    if group_col and group_col in df.columns:
        splits = GroupKFold(n_splits=n_splits).split(X, y, groups=df[group_col].values)
    else:
        splits = KFold(n_splits=n_splits, shuffle=True, random_state=42).split(X)
    errors = []
    for fold, (tr, te) in enumerate(splits):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        _score(res["Train-mean baseline"], yte, np.full(len(yte), ytr.mean()))
        pr = Ridge(alpha=1.0, random_state=42).fit(df.iloc[tr][PROFILE_ONLY].values, ytr)
        _score(res["Ridge (profile + GPA only)"], yte, pr.predict(df.iloc[te][PROFILE_ONLY].values))
        _score(res["Linear Regression"], yte, LinearRegression().fit(Xtr, ytr).predict(Xte))
        _score(res["Ridge Regression"], yte, Ridge(alpha=1.0, random_state=42).fit(Xtr, ytr).predict(Xte))
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(Xtr, ytr)
        _score(res["Random Forest"], yte, rf.predict(Xte))
        gb = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150,
                                           min_samples_leaf=40, random_state=42).fit(Xtr, ytr)
        _score(res["Gradient Boosting (all features)"], yte, gb.predict(Xte))
        try:
            adv = CausalAdvisor(n_estimators=60, seed=fold).fit(df.iloc[tr])
            _score(res["Causal DML (cross-fitted)"], yte,
                   np.clip(adv.predict_outcome(df.iloc[te]), 0, 1))
        except Exception as e:
            errors.append(f"Fold {fold}: {type(e).__name__} – {e}")
    summary = {}
    for m, met in res.items():
        if met["rmse"]:
            summary[m] = {"RMSE (↓)": f"{np.mean(met['rmse']):.4f} ± {np.std(met['rmse']):.4f}",
                          "MAE (↓)": f"{np.mean(met['mae']):.4f} ± {np.std(met['mae']):.4f}",
                          "R2 (↑)": f"{np.mean(met['r2']):.4f} ± {np.std(met['r2']):.4f}"}
        else:
            summary[m] = {"RMSE (↓)": "N/A", "MAE (↓)": "N/A", "R2 (↑)": "N/A"}
    if errors:
        st.warning("Causal DML failed on some folds:")
        for e in errors:
            st.write(f"- {e}")
    return pd.DataFrame(summary).T


@st.cache_data(show_spinner=False)
def cached_cv(path: str, mtime: float, group_col: Optional[str] = None) -> pd.DataFrame:
    """Cached so Streamlit reruns do not refit the cross-validation every click."""
    from cognet.dataprep import load_and_clean
    df, _ = load_and_clean(path)
    return run_cross_validation_with_baselines(df, 5, group_col)
