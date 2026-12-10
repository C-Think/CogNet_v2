import numpy as np
import pandas as pd

from cognet.faithfulness import check_explanation
from cognet.policy_eval import replay_evaluation, style_match_score


def _sim(n_students=120, k=4, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_students):
        prof = rng.uniform(0, 1, 4); gpa = rng.uniform(2, 4)
        for j in range(k):
            f = rng.uniform(0, 1, 3)
            # true effect: practical content helps active students, visual helps visual students
            y = 0.3 + 0.08 * gpa + 0.25 * f[1] * (prof[2] - 0.5) + 0.2 * f[0] * (prof[0] - 0.5) + rng.normal(0, 0.03)
            rows.append({"Student_ID": f"S{s}", "group_id": f"S{s}", "course_taken": f"C{j}",
                         "visual": prof[0], "sensing": prof[1], "active": prof[2], "global": prof[3],
                         "prior_gpa": gpa, "C_vis": f[0], "C_prac": f[1], "C_struct": f[2], "final_grade": y})
    return pd.DataFrame(rows)


def test_replay_policy_ranking():
    res = replay_evaluation(_sim(), n_splits=3, n_estimators=40, n_boot=300)
    s = res["summary"].set_index("policy")
    assert s.loc["oracle", "regret"] == 0
    assert s.loc["cognet", "mean_grade"] > s.loc["random", "mean_grade"]
    assert s.loc["cognet", "hit_at_1"] > 0.25 + 0.1          # clearly above chance (1/4)
    assert set(res["paired_differences"]["comparison"]) >= {"cognet - random", "cognet - popularity"}


def test_style_match_bounds():
    r = {"visual": 1, "sensing": 1, "active": 1, "global": 0, "C_vis": 1, "C_prac": 1, "C_struct": 1}
    assert style_match_score(r) == 1.0


def test_faithfulness_labels():
    best = {"ite": 0.0123, "ite_ci": [-0.004, 0.0286], "base_grade": 0.512, "predicted_grade": 0.524,
            "impact_parts": {"C_vis": 0.006, "C_prac": 0.009, "C_struct": -0.003}}
    profile = {"visual": 0.8, "sensing": 0.3, "active": 0.7, "global": 0.4}
    facts = ["CS301 Databases covers SQL joins and normalization", "Lab: hands-on SQL query projects"]
    text = ("We recommend CS301 - Databases for you. Your predicted grade impact is +0.0123 (interval -0.004 "
            "to +0.0286). As a visual learner, diagrams help you. You prefer sensing activities. "
            "The practical lab work raises your predicted grade. The structured format increases your grade. "
            "The course covers SQL joins and normalization. It also includes a module on quantum cryptography. "
            "Your predicted grade is 0.61.")
    r = check_explanation(text, "CS301 - Databases", best, profile, facts)
    lab = {(c["type"], c["claim"]): c["label"] for c in r["claims"]}
    assert lab[("recommend", "CS301 - Databases")] == "supported"
    assert lab[("number", "+0.0123")] == "supported"
    assert lab[("number", "0.61")] == "contradicted"
    assert lab[("preference", "visual")] == "supported"
    assert lab[("preference", "sensing")] == "contradicted"         # sensing = 0.3 -> intuitive
    assert lab[("direction", "C_prac up")] == "supported"
    assert lab[("direction", "C_struct up")] == "contradicted"
    labels = [c["label"] for c in r["claims"] if c["type"] == "content"]
    assert "supported" in labels and "not_found" in labels
    assert 0 < r["faithfulness"] < 1


def test_faithfulness_modality_and_hedge():
    best = {"ite": 0.09, "ite_ci": [0.07, 0.11], "impact_parts": {"C_prac": 0.04}}
    facts = ["sdn – delivered via → project", "computer networks – covers → routing"]
    text = ("Its practical, project-based work is associated with a higher predicted grade for you. "
            "Credit hours are unavailable, and the course information does not confirm a separate lab. "
            "It includes a module on quantum cryptography.")
    r = check_explanation(text, "Computer Networks", best, {"visual": .5, "sensing": .6, "active": .4, "global": .7}, facts)
    content = [c["label"] for c in r["claims"] if c["type"] == "content"]
    assert content == ["supported", "not_found"]


def test_no_cross_course_edges():
    from cognet.graph.store import InMemoryGraphStore
    g = InMemoryGraphStore()
    g.add_triples([("ai", "Course", "COVERS", "llms", "Topic"), ("ds", "Course", "COVERS", "llms", "Topic"),
                   ("llms", "Topic", "DELIVERED_VIA", "lecture", "Modality")])
    heads = {h for h, r, t, s in g.neighborhood(["ai"], hops=3)}
    assert "ds" not in heads


def test_topic_variants_merge():
    from cognet.graph.store import _topic_key as k
    assert k("data scientist skill sets") == k("data science skill sets")
    assert k("software life cycle") == k("software lifecycle")
    assert k("big data hype") != k("data science hype")
