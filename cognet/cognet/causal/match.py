"""Learning-style match between a student's FSLSM profile and a course's style features.

Each FSLSM scale is bipolar, and the stored score is the first pole (visual / sensing / active / global).
A course feature is a position on the same scale, so the match is SIMILARITY, not a product:
    match = 1 - |student - course|
A product (score x feature) wrongly gives a verbal student (visual = 0.09) a near-zero match with every course and
rewards courses just for having high features. Structured, step-by-step courses are the sequential pole of the
Sequential-Global scale (Felder-Silverman), so the student's affinity is (1 - global). Set STRUCT_POLARITY = "global"
to flip this if your dataset defines C_struct the other way round.
"""
from typing import Dict

STRUCT_POLARITY = "sequential"          # theory default (Felder-Silverman)
POLARITY_SOURCE = "theory default"


def set_struct_polarity_from_model(model, alpha: float = 0.05) -> str:
    """Keep the style-fit heuristic consistent with the FITTED causal model.
    The causal layer estimates gamma[C_struct x global]: positive and significant means structured courses help
    GLOBAL learners more in this dataset; negative and significant means they help SEQUENTIAL learners. If the data
    are silent (p >= alpha) the theory default is kept. Without this, the fallback ranking and the causal model can
    disagree in sign, and the report contradicts itself."""
    global STRUCT_POLARITY, POLARITY_SOURCE
    try:
        row = model.coef_table().loc["gamma[C_struct x global]"]
        if row.p < alpha:
            STRUCT_POLARITY = "global" if row.coef > 0 else "sequential"
            POLARITY_SOURCE = f"data (gamma = {row.coef:+.3f}, p = {row.p:.3g})"
    except Exception:
        pass
    return STRUCT_POLARITY


def style_match(profile: Dict[str, float], feats: Dict[str, float]) -> Dict[str, float]:
    glob = profile["global"]
    struct_aff = (1.0 - glob) if STRUCT_POLARITY == "sequential" else glob
    m = {
        "Visual": 1 - abs(profile["visual"] - feats.get("C_vis", 0.5)),
        "Sensing": 1 - abs(profile["sensing"] - feats.get("C_prac", 0.5)),
        "Global": 1 - abs(struct_aff - feats.get("C_struct", 0.5)),
        "Active": 1 - abs(profile["active"] - 0.5),          # no course feature for Active-Reflective: neutral proxy
    }
    m["overall"] = (m["Visual"] + m["Sensing"] + m["Global"]) / 3.0
    return m
