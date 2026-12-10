"""Checks for the Dec-08 causal upgrades: paired ranking test, within-student robustness, polarity sync."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cognet.causal.advisor import CausalAdvisor, fixed_effects_robustness, T_COLS, X_COLS
from cognet.causal import match


def _panel(n_students=1000, k=4, seed=0, beta=(0.10, 0.10, 0.10), confound=0.0, gamma_struct_global=0.2):
    r = np.random.default_rng(seed)
    sid = np.repeat(np.arange(n_students), k)
    X = np.repeat(r.uniform(0, 1, (n_students, 4)), k, 0)
    ability = np.repeat(r.normal(0, 1, n_students), k)                  # UNOBSERVED
    gpa = np.clip(2.8 + 0.3 * ability + r.normal(0, .2, len(sid)) * 0, 1.5, 4)
    T = np.clip(r.uniform(0.1, 0.9, (len(sid), 3)) + confound * ability[:, None] * 0.1, 0, 1)
    tau_s = beta[2] + gamma_struct_global * (X[:, 3] - 0.5)
    y = (0.3 + 0.08 * ability + beta[0] * T[:, 0] + beta[1] * T[:, 1] + tau_s * T[:, 2] + r.normal(0, .08, len(sid)))
    df = pd.DataFrame(X, columns=X_COLS)
    df["prior_gpa"] = 2.8 + 0.01 * r.normal(size=len(sid))            # GPA does NOT capture ability here
    df[T_COLS] = T
    df["final_grade"] = y
    df["group_id"] = sid.astype(str)
    df["course_taken"] = np.tile([f"c{i}" for i in range(k)], n_students)
    return df


def test_paired_test_separates_when_marginal_cis_overlap():
    m = CausalAdvisor(n_estimators=60).fit(_panel())
    prof = dict(zip(X_COLS, [0.5, 0.5, 0.5, 0.5]))
    feats = {"A": {"C_vis": 0.5, "C_prac": 0.62, "C_struct": 0.6}, "B": {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.6}}
    tab, dist = m.recommend(prof, feats)
    a, b = tab.iloc[0], tab.iloc[1]
    assert a.course == "A" and dist
    noisy, dist2 = m.recommend(prof, feats, feature_sd={c: {t: 0.3 for t in T_COLS} for c in feats})
    assert not dist2                                     # large extraction noise must block a causal claim


def test_student_fixed_effects_remove_unobserved_ability():
    df = _panel(confound=3.0, beta=(0.0, 0.0, 0.0), gamma_struct_global=0.0)
    fe = fixed_effects_robustness(df)
    pooled = fe[(fe.specification.str.startswith("pooled")) & (fe.term == "beta[C_vis]")].iloc[0]
    within = fe[(fe.specification == "student fixed effects") & (fe.term == "beta[C_vis]")].iloc[0]
    assert pooled.p < 0.01                               # pooled is fooled by ability
    assert abs(within.coef) < 3 * within.se + 0.01       # within-student recovers the true zero


def test_polarity_follows_data():
    m = CausalAdvisor(n_estimators=60).fit(_panel(gamma_struct_global=0.4))
    assert match.set_struct_polarity_from_model(m) == "global"


def test_fallback_never_picks_a_clearly_worse_course():
    m = CausalAdvisor(n_estimators=60).fit(_panel())
    prof = dict(zip(X_COLS, [0.2, 0.15, 0.3, 0.3]))
    feats = {"SAD": {"C_vis": 0.5, "C_prac": 0.8, "C_struct": 0.8},
             "PDC": {"C_vis": 0.2, "C_prac": 0.8, "C_struct": 0.8},
             "ToA": {"C_vis": 0.5, "C_prac": 0.3, "C_struct": 0.3}}
    sd = {c: {t: 0.10 for t in T_COLS} for c in feats}
    tab, dist = m.recommend(prof, feats, feature_sd=sd)
    tied = set(tab.loc[tab.tied_with_best, "course"])
    assert tab.loc[0, "course"] in tied and "ToA" not in tied


def test_model_tiebreak_prefers_personalised_estimate_over_similarity():
    """Verbal student, but the fitted tau for visual content is positive: the model must not pick the low-visual
    course just because it is 'similar' to the student (Student_52 case)."""
    m = CausalAdvisor(n_estimators=60).fit(_panel(beta=(0.12, 0.10, 0.05)))
    prof = dict(zip(X_COLS, [0.27, 0.32, 0.36, 0.14]))
    feats = {"CN": {"C_vis": 0.65, "C_prac": 0.75, "C_struct": 0.8}, "DB": {"C_vis": 0.30, "C_prac": 0.70, "C_struct": 0.85}}
    tab, _ = m.recommend(prof, feats, feature_sd={c: {t: 0.10 for t in T_COLS} for c in feats})
    assert tab.loc[0, "course"] == "CN"


def test_displayed_interval_includes_feature_noise():
    m = CausalAdvisor(n_estimators=60).fit(_panel())
    x = np.array([0.3, 0.3, 0.3, 0.3])
    f = {"C_vis": 0.7, "C_prac": 0.7, "C_struct": 0.8}
    _, lo0, hi0 = m.impact(x, f)
    _, lo1, hi1 = m.impact(x, f, feature_sd={t: 0.10 for t in T_COLS})
    assert hi1 - lo1 > hi0 - lo0


def test_truncated_topic_fragments_are_merged():
    from cognet.graph.store import sanitize_triples
    tr = [("cn", "Course", "COVERS", "transport layer", "Topic"), ("cn", "Course", "COVERS", "transport lay", "Topic"),
          ("cn", "Course", "COVERS", "neural networks", "Topic"), ("cn", "Course", "COVERS", "neural networks overview", "Topic")]
    tails = {t for _, _, _, t, _ in sanitize_triples("cn", tr)}
    assert "transport lay" not in tails and {"transport layer", "neural networks", "neural networks overview"} <= tails


def test_schedule_placeholders_and_variants_are_cleaned():
    from cognet.graph.store import sanitize_triples
    C = "theory of automata"
    raw = [(C, "Course", "COVERS", x, "Topic") for x in
           ["chapter 10", "chapter 2", "4: regular expressions", "regular expressions",
            "properties of context‐free languages", "properties of context-free languages"]]
    raw += [("chapter 3", "Topic", "SCHEDULED_IN", "week 1", "Week")]
    tails = [t for _, _, r, t, _ in sanitize_triples(C, raw) if r == "COVERS"]
    assert sorted(tails) == ["properties of context-free languages", "regular expressions"]
    SE = "software engineering"
    se = [(SE, "Course", "COVERS", x, "Topic") for x in
          ["software lifecycle", "software life cycle", "requirement analysis", "requirements analysis", "system architectures"]]
    assert len(sanitize_triples(SE, se)) == 3
