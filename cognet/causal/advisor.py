"""
cognet/causal/advisor.py  --  replaces the hand-weighted "legacy" formula with LEARNED effects.

Model (partially-linear, cross-fitted DML, multi-treatment):
    Y - E[Y|X,W]  =  sum_k  tau_k(x) * ( T_k - E[T_k|X,W] )  +  noise
    tau_k(x)      =  beta_k + gamma_k . (x - xbar)          x = FSLSM profile (4 dims)

    Y = final_grade, T = [C_vis, C_prac, C_struct], X = [visual, sensing, active, global], W = [prior_gpa]

Why this form: with R^2 ~ 5% in your data, a forest CATE would mostly fit noise. A linear
effect-modification layer on top of flexible nuisance models is honest, interpretable and
lets you TEST the FSLSM matching hypothesis directly (gamma for matched pairs).

Only needs numpy / pandas / scipy / scikit-learn.  (EconML can be used as a cross-check.)
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, GroupKFold

T_COLS = ["C_vis", "C_prac", "C_struct"]
X_COLS = ["visual", "sensing", "active", "global"]
W_COLS = ["prior_gpa"]
# FSLSM "matching hypothesis": treatment k should help most for the matched pole
MATCHED = {"C_vis": "visual", "C_prac": "sensing", "C_struct": "global"}


def _rf(seed=0, n_estimators=150):
    return RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=20, max_depth=6,
                                 random_state=seed, n_jobs=-1)


def _ridge(seed=0):
    """Linear outcome learner (standardised ridge, penalty chosen by internal CV)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))


OUTCOME_LEARNERS = {"ridge": _ridge, "gbm": None}      # gbm filled in below (defined after this function)


def select_outcome_learner(Z, Y, groups=None, seed=0, n_splits=3):
    """Pick the outcome nuisance learner by student-grouped cross-validated MSE (a two-candidate 'super learner').
    DML only needs a good predictor of E[Y | Z]; on the simulated data the linear learner wins (held-out R2 mean
    0.362 vs 0.348 for boosted trees) with unchanged causal estimates."""
    if groups is not None and len(pd.unique(groups)) >= n_splits:
        codes = pd.factorize(pd.Series(groups).astype(str))[0]
        order = np.random.RandomState(seed).permutation(codes.max() + 1)
        splits = list(GroupKFold(n_splits).split(Z, groups=order[codes]))
    else:
        splits = list(KFold(n_splits, shuffle=True, random_state=seed).split(Z))
    mse = {}
    for name, make in OUTCOME_LEARNERS.items():
        err = 0.0
        for tr, te in splits:
            err += float(((Y[te] - make(seed).fit(Z[tr], Y[tr]).predict(Z[te])) ** 2).sum())
        mse[name] = err / len(Y)
    return min(mse, key=mse.get), mse


def _gbm(seed=0):
    """Outcome nuisance model E[Y|X,W]: gradient boosting beats RF/linear out-of-sample on this data
    (held-out R2 ~0.06 vs ~0.047 linear)."""
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150,
                                         min_samples_leaf=40, random_state=seed)


OUTCOME_LEARNERS["gbm"] = _gbm


def _design(Tr: np.ndarray, Xc: np.ndarray) -> np.ndarray:
    """[Tr (3) | Tr_k * Xc (3 x 4)]  ->  n x 15"""
    blocks = [Tr] + [Tr[:, [k]] * Xc for k in range(Tr.shape[1])]
    return np.hstack(blocks)


def _param_names() -> List[str]:
    names = [f"beta[{t}]" for t in T_COLS]
    for t in T_COLS:
        names += [f"gamma[{t} x {x}]" for x in X_COLS]
    return names


def _hc3(D: np.ndarray, y: np.ndarray):
    xtx_inv = np.linalg.inv(D.T @ D)
    theta = xtx_inv @ D.T @ y
    e = y - D @ theta
    h = np.einsum("ij,jk,ik->i", D, xtx_inv, D)
    meat = (D * (e / (1 - h))[:, None]).T @ (D * (e / (1 - h))[:, None])
    return theta, xtx_inv @ meat @ xtx_inv, e


def _cluster_cov(D: np.ndarray, y: np.ndarray, groups):
    """Cluster-robust (CR1) covariance: rows from the same course/cluster are not independent."""
    xtx_inv = np.linalg.inv(D.T @ D)
    theta = xtx_inv @ D.T @ y
    e = y - D @ theta
    codes, uniq = pd.factorize(pd.Series(groups).astype(str))
    G, (n, k) = len(uniq), D.shape
    S = np.zeros((G, k))
    np.add.at(S, codes, D * e[:, None])
    c = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    return theta, c * xtx_inv @ (S.T @ S) @ xtx_inv, e, G


@dataclass
class Rec:
    course: str
    impact: float
    ci_low: float
    ci_high: float
    lcb_rank: int


class CausalAdvisor:
    def __init__(self, n_splits: int = 5, seed: int = 0, n_estimators: int = 150):
        self.n_splits, self.seed, self.n_estimators = n_splits, seed, n_estimators

    # ---------- fitting ----------
    def _nuisance_oof(self, Z, Y, T, groups=None):
        """Cross-fitting. With `groups` (student IDs) all rows of one student fall in the same fold, so a student's
        other courses never help predict that student's own residual (no leakage across repeated entries)."""
        Yh, Th = np.zeros_like(Y), np.zeros_like(T)
        if groups is not None and len(pd.unique(groups)) >= self.n_splits:
            codes = pd.factorize(pd.Series(groups).astype(str))[0]
            order = np.random.RandomState(self.seed).permutation(codes.max() + 1)   # shuffle students, deterministic
            splits = GroupKFold(self.n_splits).split(Z, groups=order[codes])
        else:
            splits = KFold(self.n_splits, shuffle=True, random_state=self.seed).split(Z)
        make_y = OUTCOME_LEARNERS[getattr(self, "outcome_learner_", "gbm")]
        for tr, te in splits:
            Yh[te] = make_y(self.seed).fit(Z[tr], Y[tr]).predict(Z[te])
            Th[te] = _rf(self.seed, self.n_estimators).fit(Z[tr], T[tr]).predict(Z[te])   # multi-output RF
        return Yh, Th

    def fit(self, df: pd.DataFrame, cluster_col: Optional[str] = None):
        """cluster_col: e.g. 'course_taken' -> cluster-robust SEs (more conservative, recommended)."""
        Y = df["final_grade"].to_numpy(float)
        T = df[T_COLS].to_numpy(float)
        X = df[X_COLS].to_numpy(float)
        Z = df[X_COLS + W_COLS].to_numpy(float)
        self.xbar_, self.tbar_ = X.mean(0), T.mean(0)
        grp = df["group_id"].to_numpy() if "group_id" in df.columns else None
        self.outcome_learner_, self.outcome_learner_mse_ = select_outcome_learner(Z, Y, grp, self.seed)
        Yh, Th = self._nuisance_oof(Z, Y, T, grp)
        self.Yr_, self.Tr_ = Y - Yh, T - Th
        self.Xc_ = X - self.xbar_
        D = _design(self.Tr_, self.Xc_)
        if cluster_col is None and "group_id" in df.columns and df["group_id"].duplicated().any():
            cluster_col = "group_id"                         # repeated students -> cluster-robust SEs by student
        if cluster_col is not None and cluster_col in df.columns:
            self.theta_, self.cov_, self.resid_, G = _cluster_cov(D, self.Yr_, df[cluster_col].values)
            self._d = stats.t(df=max(G - 1, 1))            # t with G-1 d.o.f. for few clusters
            self.n_clusters_ = G
        else:
            self.theta_, self.cov_, self.resid_ = _hc3(D, self.Yr_)
            self._d = stats.norm
            self.n_clusters_ = None
        self.D_ = D
        # nuisance models on all data (used for holdout residuals / new rows)
        self.my_ = OUTCOME_LEARNERS[self.outcome_learner_](self.seed).fit(Z, Y)
        self.mt_ = _rf(self.seed, self.n_estimators).fit(Z, T)
        self.n_ = len(df)
        self._select_personalisation()
        self.gpa_mean_ = float(df["prior_gpa"].mean())
        self.train_df_ = df[X_COLS + W_COLS + T_COLS + ["final_grade"]].copy()
        return self

    # ---------- predictions ----------
    def baseline_grade(self, x, prior_gpa: Optional[float] = None) -> float:
        """E[grade | FSLSM profile, prior GPA] with NO course effect (course-independent baseline)."""
        gpa = self.gpa_mean_ if prior_gpa is None else float(prior_gpa)
        z = np.append(np.asarray(x, float), gpa)[None, :]
        return float(self.my_.predict(z)[0])

    def predict_outcome(self, df: pd.DataFrame) -> np.ndarray:
        """Outcome prediction for rows: E[Y|X,W] + sum_k tau_k(x) * (T_k - E[T_k|X,W])."""
        X = df[X_COLS].to_numpy(float)
        Z = df[X_COLS + W_COLS].to_numpy(float)
        T = df[T_COLS].to_numpy(float)
        taus = np.array([self._G(x) @ self.theta_ for x in X])
        return self.my_.predict(Z) + ((T - self.mt_.predict(Z)) * taus).sum(1)

    def _select_personalisation(self, n_splits: int = 5):
        """Cross-validated choice between (a) constant course effects and (b) effects that vary with the FSLSM
        profile. (b) is used only if it beats (a) by more than one standard error of the paired out-of-fold
        loss. This is what stops the model from adding noise (negative held-out R-score) when the data do not
        support personalisation."""
        n = self.n_
        D_full, D_beta = self.D_, self.D_[:, :3]
        diffs = []
        for tr, te in KFold(n_splits, shuffle=True, random_state=self.seed).split(D_full):
            tf = np.linalg.lstsq(D_full[tr], self.Yr_[tr], rcond=None)[0]
            tb = np.linalg.lstsq(D_beta[tr], self.Yr_[tr], rcond=None)[0]
            lf = (self.Yr_[te] - D_full[te] @ tf) ** 2
            lb = (self.Yr_[te] - D_beta[te] @ tb) ** 2
            diffs.append((lb - lf))                      # >0 when personalisation helps
        d = np.concatenate(diffs)
        gain, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        self.use_gamma_ = bool(gain > se)
        self.selection_info_ = {"cv_gain_per_row": gain, "cv_gain_se": se, "personalised": self.use_gamma_}

    # ---------- effects ----------
    def _G(self, x: np.ndarray) -> np.ndarray:
        xc = np.asarray(x, float) - self.xbar_
        G = np.zeros((len(T_COLS), len(self.theta_)))
        for k in range(len(T_COLS)):
            G[k, k] = 1.0
            if getattr(self, "use_gamma_", True):
                G[k, 3 + 4 * k: 3 + 4 * k + 4] = xc
        return G

    def tau(self, x, alpha=0.05):
        """Effect of +1.0 on each course feature, for a student with profile x. Returns DataFrame."""
        G = self._G(x)
        t = G @ self.theta_
        se = np.sqrt(np.diag(G @ self.cov_ @ G.T))
        z = self._d.ppf(1 - alpha / 2)
        return pd.DataFrame({"tau": t, "se": se, "lo": t - z * se, "hi": t + z * se,
                             "p": 2 * (1 - self._d.cdf(abs(t / se)))}, index=T_COLS)

    def impact(self, x, course_feats: Dict[str, float], reference: Optional[np.ndarray] = None, alpha=0.05,
               feature_sd: Optional[Dict[str, float]] = None):
        """Predicted grade impact of taking this course vs a reference course (default: dataset mean).
        feature_sd: measurement SD of this course's features (syllabus extraction); widens the interval by
        sum_k tau_k^2 sd_k^2 so the printed interval uses the same uncertainty as the paired ranking test."""
        ref = self.tbar_ if reference is None else np.asarray(reference, float)
        d = np.array([course_feats[t] for t in T_COLS]) - ref
        G = self._G(x)
        tau = G @ self.theta_
        cov_tau = G @ self.cov_ @ G.T
        m = float(d @ tau)
        var = float(d @ cov_tau @ d)
        if feature_sd:
            var += float(sum(tau[k] ** 2 * float(feature_sd.get(t, 0.0)) ** 2 for k, t in enumerate(T_COLS)))
        se = float(np.sqrt(var))
        z = self._d.ppf(1 - alpha / 2)
        return m, m - z * se, m + z * se

    def recommend(self, profile: Dict[str, float], course_features: Dict[str, Dict[str, float]],
                  feature_sd: Optional[Dict[str, Dict[str, float]]] = None, alpha: float = 0.05):
        """Rank by expected impact and test #1 vs #2 with a PAIRED difference test.

        Why not "do the two 95% intervals overlap?": both impacts use the SAME estimated tau, so their errors are
        strongly positively correlated. The right quantity is the difference (f1 - f2) . tau, whose variance is
        d' Cov(tau) d. Overlapping marginal intervals do not imply a non-significant difference (Schenker & Gentleman
        2001), so the old rule almost always fell back to style-fit.
        feature_sd: optional per-course measurement SD of the RAG/LLM course features (e.g. vote spread / 1.693).
        It is added as  sum_k tau_k^2 (sd1_k^2 + sd2_k^2), so noisy syllabus extraction widens the test honestly."""
        x = np.array([profile[c] for c in X_COLS])
        G = self._G(x)
        tau = G @ self.theta_
        cov_tau = G @ self.cov_ @ G.T
        sd = feature_sd or {}
        rows = []
        for name, f in course_features.items():
            m, lo, hi = self.impact(x, f, alpha=alpha, feature_sd=sd.get(name) if sd else None)
            rows.append({"course": name, "impact": m, "ci_low": lo, "ci_high": hi})
        out = pd.DataFrame(rows).sort_values("impact", ascending=False).reset_index(drop=True)
        out["diff_vs_next"], out["diff_se"], out["diff_p"] = np.nan, np.nan, np.nan
        sd = feature_sd or {}
        for i in range(len(out) - 1):
            a, b = out.loc[i, "course"], out.loc[i + 1, "course"]
            d = np.array([course_features[a][t] - course_features[b][t] for t in T_COLS])
            var = float(d @ cov_tau @ d)
            var += float(sum(tau[k] ** 2 * (sd.get(a, {}).get(t, 0.0) ** 2 + sd.get(b, {}).get(t, 0.0) ** 2)
                             for k, t in enumerate(T_COLS)))
            diff, se = float(d @ tau), float(np.sqrt(max(var, 1e-12)))
            out.loc[i, ["diff_vs_next", "diff_se", "diff_p"]] = [diff, se, float(2 * (1 - self._d.cdf(abs(diff) / se)))]
        # every course vs the BEST one: the fallback may only choose among courses the data cannot tell apart from it
        out["diff_vs_best"], out["p_vs_best"] = 0.0, 1.0
        a0 = out.loc[0, "course"]
        for i in range(1, len(out)):
            b = out.loc[i, "course"]
            d = np.array([course_features[a0][t] - course_features[b][t] for t in T_COLS])
            var = float(d @ cov_tau @ d) + float(sum(
                tau[k] ** 2 * (sd.get(a0, {}).get(t, 0.0) ** 2 + sd.get(b, {}).get(t, 0.0) ** 2)
                for k, t in enumerate(T_COLS)))
            diff, se = float(d @ tau), float(np.sqrt(max(var, 1e-12)))
            out.loc[i, ["diff_vs_best", "p_vs_best"]] = [diff, float(2 * (1 - self._d.cdf(abs(diff) / se)))]
        out["tied_with_best"] = out["p_vs_best"] >= alpha
        distinguishable = bool(len(out) > 1 and out.loc[0, "diff_p"] < alpha)
        return out, distinguishable

    # ---------- reporting / tests ----------
    def coef_table(self) -> pd.DataFrame:
        se = np.sqrt(np.diag(self.cov_))
        return pd.DataFrame({"coef": self.theta_, "se": se, "t": self.theta_ / se,
                             "p": 2 * (1 - self._d.cdf(abs(self.theta_ / se)))},
                            index=_param_names())

    def matching_tests(self) -> pd.DataFrame:
        """Tests the FSLSM matching hypothesis: gamma[treatment_k x matched pole] > 0."""
        names = _param_names()
        rows = []
        for t, pole in MATCHED.items():
            i = names.index(f"gamma[{t} x {pole}]")
            se = np.sqrt(self.cov_[i, i])
            z = self.theta_[i] / se
            rows.append({"pair": f"{t} x {pole}", "gamma": self.theta_[i], "se": se,
                         "p_two_sided": 2 * (1 - self._d.cdf(abs(z))),
                         "p_hyp_gamma>0": 1 - self._d.cdf(z),
                         "supports_hypothesis": bool(z > self._d.ppf(0.95))})
        gi = [i for i, n in enumerate(names) if n.startswith("gamma")]
        perm = self.modification_permutation_test()
        rows.append({"pair": f"JOINT: any effect modification ({len(gi)} gammas, permutation test)", "gamma": np.nan,
                     "se": np.nan, "p_two_sided": perm["p"],
                     "p_hyp_gamma>0": np.nan, "supports_hypothesis": np.nan})
        return pd.DataFrame(rows)

    def modification_permutation_test(self, n_perm: int = 400, seed: int = 1) -> Dict[str, float]:
        """Model-free joint test of 'the effect of the course features does not depend on the FSLSM profile'.
        Shuffles the profile across students (keeping treatment residual and outcome residual together) and
        recomputes the joint Wald statistic of the 12 interaction terms. Preferred over a chi-square or
        cluster-robust Wald test here: ~40% of courses occur only once, which makes cluster Wald tests unreliable."""
        if getattr(self, "_modperm", None) is not None:
            return self._modperm
        rng = np.random.default_rng(seed)
        gi = [i for i, n in enumerate(_param_names()) if n.startswith("gamma")]

        def wald(Xc):
            th, cv, _ = _hc3(_design(self.Tr_, Xc), self.Yr_)
            g, S = th[gi], cv[np.ix_(gi, gi)]
            return float(g @ np.linalg.solve(S, g))
        obs = wald(self.Xc_)
        null = np.array([wald(self.Xc_[rng.permutation(self.n_)]) for _ in range(n_perm)])
        self._modperm = {"wald": obs, "p": float((1 + (null >= obs).sum()) / (n_perm + 1)), "n_perm": n_perm}
        return self._modperm

    def mismatch_tests(self) -> pd.DataFrame:
        """Sensitivity analysis: matching as SIMILARITY. Regress grade on (profile pole - course feature)^2 for the
        three matched pairs, controlling for profile, GPA and the course features. Matching predicts a NEGATIVE
        coefficient (bigger mismatch -> lower grade). Bonferroni-adjusted over the 3 pairs. Exploratory: the squared
        term also absorbs curvature, so read it next to the interaction tests, not instead of them."""
        d = self.train_df_
        mm = {f"mismatch({pole},{t})": (d[pole] - d[t]) ** 2 for t, pole in MATCHED.items()}
        X = pd.concat([d[X_COLS + W_COLS + T_COLS], pd.DataFrame(mm)], axis=1)
        theta, cov, _ = _hc3(np.column_stack([np.ones(len(X)), X.values]), d["final_grade"].to_numpy(float))
        se = np.sqrt(np.diag(cov))
        rows = []
        for name in mm:
            i = 1 + list(X.columns).index(name)
            p = 2 * (1 - stats.norm.cdf(abs(theta[i] / se[i])))
            rows.append({"pair": name, "coef": theta[i], "se": se[i], "p": p, "p_bonferroni": min(1.0, 3 * p),
                         "direction": "supports matching" if theta[i] < 0 else "opposite to matching",
                         "supports_matching": bool(theta[i] < 0 and min(1.0, 3 * p) < 0.05)})
        return pd.DataFrame(rows)

    def equivalence_tests(self, delta: float = 0.10, alpha: float = 0.05) -> pd.DataFrame:
        """TOST: can effects larger than +-delta (grade units per +1.0 of a course feature) be ruled out?
        delta = 0.10 means: a 0.2 difference between two courses never moves the grade by more than 0.02."""
        names = _param_names()
        targets = [(f"beta[{t}]", f"average effect of {t}") for t in T_COLS]
        targets += [(f"gamma[{t} x {pole}]", f"effect modification {t} x {pole}") for t, pole in MATCHED.items()]
        rows = []
        for nm, lab in targets:
            i = names.index(nm)
            b, se = self.theta_[i], float(np.sqrt(self.cov_[i, i]))
            p_tost = max(1 - self._d.cdf((b + delta) / se), self._d.cdf((b - delta) / se))
            q = self._d.ppf(1 - alpha)
            rows.append({"quantity": lab, "estimate": b, "ci90_low": b - q * se, "ci90_high": b + q * se,
                         "p_tost": p_tost, f"effects beyond +-{delta} ruled out": bool(p_tost < alpha)})
        return pd.DataFrame(rows)

    # ---------- assumption checks (answer: "what about unobserved confounders, overlap, repeated records?") ----------
    def sensitivity_analysis(self, delta: float = 0.10) -> pd.DataFrame:
        """Omitted-variable-bias robustness (Cinelli & Hazlett 2020, partial-R2 form) for the DAG's unobserved node U.
        rv_delta = the strength a hidden confounder would need (partial R2 with BOTH treatment and outcome, equal) to
        shift the estimate by `delta` grade units, i.e. to hide or fake an effect of that size. Large = robust.
        rv_zero  = strength needed to explain the whole estimate away (small when the estimate is near zero).
        gpa_partial_r2_outcome benchmarks this against the strongest OBSERVED confounder, prior GPA."""
        names = _param_names()
        dof = max(self.n_ - len(names) - 1, 1)

        def rv(k):
            k2 = k * k
            return float((-k2 + np.sqrt(k2 * k2 + 4 * k2)) / 2)
        d = self.train_df_
        Xo = np.column_stack([np.ones(len(d)), d[X_COLS + W_COLS + T_COLS].to_numpy(float)])
        y = d["final_grade"].to_numpy(float)
        full = np.linalg.lstsq(Xo, y, rcond=None)[0]
        rss_f = float(((y - Xo @ full) ** 2).sum())
        j = 1 + (X_COLS + W_COLS + T_COLS).index("prior_gpa")
        red = np.linalg.lstsq(np.delete(Xo, j, 1), y, rcond=None)[0]
        rss_r = float(((y - np.delete(Xo, j, 1) @ red) ** 2).sum())
        gpa_r2 = (rss_r - rss_f) / rss_r
        rows = []
        targets = [(f"beta[{t}]", f"average effect of {t}") for t in T_COLS]
        targets += [(f"gamma[{t} x {pole}]", f"effect modification {t} x {pole}") for t, pole in MATCHED.items()]
        for nm, lab in targets:
            i = names.index(nm)
            b, se = float(self.theta_[i]), float(np.sqrt(self.cov_[i, i]))
            t = b / se
            rows.append({"quantity": lab, "estimate": b, "t": t,
                         "rv_zero": rv(abs(t) / np.sqrt(dof)),
                         f"rv_hide_{delta}": rv(delta / (se * np.sqrt(dof))),
                         "gpa_partial_r2_outcome": float(gpa_r2)})
        return pd.DataFrame(rows)

    def overlap_diagnostics(self) -> pd.DataFrame:
        """Positivity / overlap for continuous treatments: how much of each course feature is explained by the
        covariates (out-of-fold). R2 near 0 = treatment is not determined by who the student is (good overlap, little
        confounding by observables); R2 near 1 = near-deterministic assignment, causal estimates are extrapolation."""
        rows = []
        for k, t in enumerate(T_COLS):
            raw = self.train_df_[t].to_numpy(float)
            r2 = 1 - float(np.var(self.Tr_[:, k])) / float(np.var(raw))
            rows.append({"treatment": t, "sd_raw": float(raw.std()), "sd_residual": float(self.Tr_[:, k].std()),
                         "R2_treatment_given_covariates": r2,
                         "min": float(raw.min()), "p05": float(np.quantile(raw, .05)),
                         "p95": float(np.quantile(raw, .95)), "max": float(raw.max()),
                         "overlap_ok": bool(r2 < 0.5 and self.Tr_[:, k].std() > 0.05)})
        return pd.DataFrame(rows)

    def permutation_refutation(self, n_perm: int = 500, seed: int = 1) -> Dict[str, float]:
        """Placebo test: shuffle treatment residuals across students. If the real fit is not
        better than shuffled ones, there is no detectable treatment signal."""
        rng = np.random.default_rng(seed)

        def r2(Tr):
            D = _design(Tr, self.Xc_)
            th = np.linalg.lstsq(D, self.Yr_, rcond=None)[0]
            r = self.Yr_ - D @ th
            return 1 - (r @ r) / (self.Yr_ @ self.Yr_)
        obs = r2(self.Tr_)
        null = np.array([r2(self.Tr_[rng.permutation(self.n_)]) for _ in range(n_perm)])
        return {"observed_r2": float(obs), "null_mean": float(null.mean()),
                "null_95pct": float(np.quantile(null, .95)),
                "perm_p": float((1 + (null >= obs).sum()) / (n_perm + 1))}

    # ---------- honest out-of-sample evaluation ----------
    def holdout_eval(self, df_test: pd.DataFrame) -> Dict:
        """Call on a model fitted on TRAIN rows only, with df_test held out."""
        Y = df_test["final_grade"].to_numpy(float)
        T = df_test[T_COLS].to_numpy(float)
        X = df_test[X_COLS].to_numpy(float)
        Z = df_test[X_COLS + W_COLS].to_numpy(float)
        Yr, Tr = Y - self.my_.predict(Z), T - self.mt_.predict(Z)
        taus = np.array([self._G(x) @ self.theta_ for x in X])         # n x 3
        pred = (Tr * taus).sum(1)
        const = Tr @ self.theta_[:3]
        loss = lambda p: float(((Yr - p) ** 2).sum())
        yhat = self.my_.predict(Z) + pred
        sst = float(((Y - Y.mean()) ** 2).sum())
        out = {"R2_outcome_profile_only": 1 - float(((Y - self.my_.predict(Z)) ** 2).sum()) / sst,
               "R2_outcome_with_course_effects": 1 - float(((Y - yhat) ** 2).sum()) / sst,
               "R_score_vs_zero_effect": 1 - loss(pred) / loss(0 * pred),
               "R_score_vs_constant_effect": 1 - loss(pred) / loss(const),
               "n_test": len(df_test)}
        calib = []
        for k, t in enumerate(T_COLS):
            if taus[:, k].std() < 1e-12:                 # constant effects selected: no heterogeneity to calibrate
                continue
            q = pd.qcut(taus[:, k], 3, labels=["low", "mid", "high"], duplicates="drop")
            for lab in q.categories:
                m = (q == lab)
                slope = float((Yr[m] * Tr[m, k]).sum() / (Tr[m, k] ** 2).sum())
                calib.append({"treatment": t, "tau_tercile": lab,
                              "mean_predicted": float(taus[m, k].mean()), "observed_slope": slope})
        out["calibration"] = pd.DataFrame(calib, columns=["treatment", "tau_tercile", "mean_predicted", "observed_slope"])
        return out


def fixed_effects_robustness(df: pd.DataFrame) -> pd.DataFrame:
    """Design-based robustness for the manuscript. Each Student_ID has several courses, so the SAME student can be
    compared with themself across courses (within-student / student fixed effects). This removes every stable
    student trait (ability, motivation, prior GPA, the FSLSM profile itself), observed or not, which is a much stronger
    answer to 'unobserved confounding' than adding covariates. Adding course fixed effects further removes course
    difficulty, so only variation of the same course across offerings/universities identifies the effects.

    Rows: pooled (current DML-style specification, OLS form), student FE, student + course FE.
    Columns: average effects beta_k and the FSLSM matching interactions gamma, student-clustered SEs."""
    if "group_id" not in df.columns:
        raise ValueError("needs group_id (student) to compute within-student estimates")
    y = df["final_grade"].to_numpy(float)
    T = df[T_COLS].to_numpy(float)
    Xc = df[X_COLS].to_numpy(float) - df[X_COLS].to_numpy(float).mean(0)
    D = _design(T, Xc)
    g = df["group_id"].astype(str).to_numpy()

    def dm(a):
        a = pd.DataFrame(a)
        return (a - a.groupby(g).transform("mean")).to_numpy(float)

    def fit(cols, yy):
        Xm = np.column_stack(cols)
        xtx = np.linalg.pinv(Xm.T @ Xm)
        b = xtx @ Xm.T @ yy
        e = yy - Xm @ b
        codes = pd.factorize(g)[0]
        S = np.zeros((codes.max() + 1, Xm.shape[1]))
        np.add.at(S, codes, Xm * e[:, None])
        G_ = codes.max() + 1
        c = G_ / max(G_ - 1, 1)
        return b, np.sqrt(np.diag(c * xtx @ (S.T @ S) @ xtx))

    names = _param_names()
    matched_idx = [names.index(f"gamma[{t} x {p}]") for t, p in MATCHED.items()]
    keep = list(range(3)) + matched_idx
    specs = {}
    b, s = fit([np.ones(len(y)), df[X_COLS + W_COLS].to_numpy(float), D], y)
    off = 1 + len(X_COLS) + len(W_COLS)
    specs["pooled (profile + GPA controls)"] = (b[off:off + D.shape[1]], s[off:off + D.shape[1]])
    yw, Dw = dm(y).ravel(), dm(D)
    specs["student fixed effects"] = fit([Dw], yw)
    if "course_taken" in df.columns and df["course_taken"].nunique() > 1:
        C = pd.get_dummies(df["course_taken"].astype(str), drop_first=True).to_numpy(float)
        b, s = fit([Dw, dm(C)], yw)
        specs["student + course fixed effects"] = (b[:D.shape[1]], s[:D.shape[1]])
    rows = []
    for spec, (b, s) in specs.items():
        for i in keep:
            z = b[i] / s[i]
            rows.append({"specification": spec, "term": names[i], "coef": float(b[i]), "se": float(s[i]),
                         "p": float(2 * (1 - stats.norm.cdf(abs(z))))})
    return pd.DataFrame(rows)


def train_test_report(df: pd.DataFrame, test_size=0.2, seed=0, n_estimators: int = 150,
                      cluster_col: Optional[str] = None) -> Dict:
    rng = np.random.default_rng(seed)
    if "group_id" in df.columns:                      # hold out whole students: no student in both train and test
        ids = pd.unique(df["group_id"]); ids = ids[rng.permutation(len(ids))]
        test_ids = set(ids[int(len(ids) * (1 - test_size)):])
        m = df["group_id"].isin(test_ids).to_numpy()
        tr, te = df[~m], df[m]
    else:
        idx = rng.permutation(len(df)); cut = int(len(df) * (1 - test_size))
        tr, te = df.iloc[idx[:cut]], df.iloc[idx[cut:]]
    model = CausalAdvisor(seed=seed, n_estimators=n_estimators).fit(tr, cluster_col)
    return model.holdout_eval(te)
