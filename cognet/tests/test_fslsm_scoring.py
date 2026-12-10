"""CogNet's quiz must score exactly like the data-collection survey v2 (standard Felder-Soloman key)."""
import os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cognet.fslsm import FSLSMAgent, FSLSM_QUESTIONS


def _profile(raw):
    ag = FSLSMAgent(llm=None)
    ag.answers = [(dim, 1 if ch == pole else -1) for (q, dim, pole), ch in zip(FSLSM_QUESTIONS, raw)]
    return ag.compute_profile()


def test_eleven_items_per_scale_and_item_42_is_sensing():
    assert Counter(d for _, d, _ in FSLSM_QUESTIONS) == {"ACT_REF": 11, "SEN_INT": 11, "VIS_VER": 11, "SEQ_GLO": 11}
    assert FSLSM_QUESTIONS[41][1] == "SEN_INT" and "long calculations" in FSLSM_QUESTIONS[41][0]


def test_option_a_on_sequential_items_means_sequential():
    raw = "".join("a" if d == "SEQ_GLO" else "b" for _, d, _ in FSLSM_QUESTIONS)
    p = _profile(raw)
    assert p["global"] == 0.0 and p["sequential"] == 1.0


def test_matches_survey_record():
    # the real v2 survey record from the sheet: Visual .6364, Sensing .2727, Active .4545, Global .3636
    p = _profile("bbaabbaabbbbaababbabbabbbaaaabaaabaaabababba")
    assert [round(p[k], 4) for k in ("visual", "sensing", "active", "global")] == [0.6364, 0.2727, 0.4545, 0.3636]
