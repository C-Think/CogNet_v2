"""Simulation check: does the estimator recover KNOWN effects?  (thesis: 'validation on synthetic ground truth')
   pytest -q tests/   or   python tests/test_causal_recovery.py"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cognet.causal.advisor import CausalAdvisor, T_COLS, X_COLS


def simulate(n=4000, seed=0, beta=(0.00, -0.05, 0.03), gamma_vis_visual=0.10):
    r = np.random.default_rng(seed)
    X = r.uniform(0, 1, (n, 4))
    gpa = r.uniform(2, 4, n)
    T = r.uniform(0.1, 1, (n, 3))                      # as-if randomised course features
    tau_vis = beta[0] + gamma_vis_visual * (X[:, 0] - 0.5)
    y = (0.3 + 0.05 * X[:, 0] + 0.05 * X[:, 2] + 0.08 * gpa
         + tau_vis * T[:, 0] + beta[1] * T[:, 1] + beta[2] * T[:, 2] + r.normal(0, 0.1, n))
    df = pd.DataFrame(X, columns=X_COLS); df["prior_gpa"] = gpa
    df[T_COLS] = T; df["final_grade"] = y
    return df


def test_recovers_average_effects():
    m = CausalAdvisor(n_estimators=60).fit(simulate())
    tab = m.coef_table()
    for name, true in [("beta[C_vis]", 0.0), ("beta[C_prac]", -0.05), ("beta[C_struct]", 0.03)]:
        row = tab.loc[name]
        assert abs(row.coef - true) < 3 * row.se + 0.01, (name, row.coef, true)


def test_detects_effect_modification():
    m = CausalAdvisor(n_estimators=60).fit(simulate(n=6000, gamma_vis_visual=0.30))
    mt = m.matching_tests()
    row = mt[mt.pair == "C_vis x visual"].iloc[0]
    assert row.gamma > 0 and row.p_two_sided < 0.05


def test_null_world_is_not_overclaimed():
    df = simulate(beta=(0, 0, 0), gamma_vis_visual=0.0)
    m = CausalAdvisor(n_estimators=60).fit(df)
    joint = m.matching_tests().iloc[-1]["p_two_sided"]
    assert joint > 0.01        # should not scream 'effect modification' when there is none


def test_equivalence_rules_out_large_effects_only_when_true():
    null = CausalAdvisor(n_estimators=60).fit(simulate(beta=(0, 0, 0), gamma_vis_visual=0.0))
    eq = null.equivalence_tests(delta=0.10)
    assert eq.iloc[:3, -1].all()                       # null world: effects beyond +-0.10 are ruled out
    big = CausalAdvisor(n_estimators=60).fit(simulate(beta=(0.30, 0, 0), gamma_vis_visual=0.0))
    assert not big.equivalence_tests(delta=0.10).iloc[0, -1]   # real 0.30 effect must NOT be 'ruled out'


def test_permutation_joint_test_has_power():
    m = CausalAdvisor(n_estimators=60).fit(simulate(n=6000, gamma_vis_visual=0.40))
    assert m.modification_permutation_test(n_perm=200)["p"] < 0.05


if __name__ == "__main__":
    for f in (test_recovers_average_effects, test_detects_effect_modification, test_null_world_is_not_overclaimed,
              test_equivalence_rules_out_large_effects_only_when_true, test_permutation_joint_test_has_power):
        f(); print("PASS", f.__name__)


def test_sensitivity_and_overlap_shapes():
    import numpy as np, pandas as pd
    from cognet.causal.advisor import CausalAdvisor
    rng = np.random.default_rng(0)
    n = 1200
    df = pd.DataFrame({"visual": rng.uniform(0, 1, n), "sensing": rng.uniform(0, 1, n), "active": rng.uniform(0, 1, n),
                       "global": rng.uniform(0, 1, n), "prior_gpa": rng.uniform(2, 4, n),
                       "C_vis": rng.uniform(0.1, 1, n), "C_prac": rng.uniform(0.1, 1, n), "C_struct": rng.uniform(0.1, 1, n)})
    df["final_grade"] = 0.2 + 0.15 * df.prior_gpa + 0.2 * df.C_vis + rng.normal(0, 0.05, n)
    m = CausalAdvisor().fit(df)
    s = m.sensitivity_analysis(); o = m.overlap_diagnostics()
    assert len(s) == 6 and len(o) == 3 and (o.overlap_ok).all()
    assert s.loc[s.quantity.str.contains("C_vis") & s.quantity.str.contains("average"), "rv_zero"].iloc[0] > 0.3  # strong true effect
