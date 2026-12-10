"""Claim-level faithfulness check for the LLM explanation (deterministic, no second LLM call).

Each sentence of the explanation is scanned for checkable claims and every claim is labelled
  supported      matches the causal result / profile / knowledge graph
  contradicted   conflicts with them (a hallucination or an error)
  not_found      a course-content claim with no matching fact in the retrieved graph facts
Sentences without a checkable claim are counted but not scored.

Claim types
  number       any decimal number must equal a reported value (impact, CI bounds, grades, parts, p-values)
               within the rounding implied by its printed precision (sign-aware)
  recommend    a sentence that says a course is recommended must name the recommended course
  preference   "you prefer / you are a ... learner / your ... preference" must match the profile side (>0.5)
  direction    "visual / practical / structured ... raises (lowers) your grade" must match the sign of the impact part
  content      sentences about topics, labs, projects or modules must share at least 2 content words with a graph fact

faithfulness = supported / (supported + contradicted + not_found)
"""
import json
import os
import re
import time
from typing import Dict, Iterable, List, Optional

POLES = {  # word -> (profile key, side) ; side True means value > 0.5
    "visual": ("visual", True), "verbal": ("visual", False),
    "sensing": ("sensing", True), "intuitive": ("sensing", False),
    "active": ("active", True), "reflective": ("active", False),
    "global": ("global", True), "sequential": ("global", False),
}
FEATURE_WORDS = {"C_vis": ("visual", "diagram", "visuals"), "C_prac": ("practical", "hands-on", "lab", "applied"),
                 "C_struct": ("structured", "structure", "step-by-step", "organised", "organized")}
UP = ("raise", "raises", "increase", "increases", "higher", "boost", "boosts", "improve", "improves", "positive")
DOWN = ("lower", "lowers", "decrease", "decreases", "reduce", "reduces", "negative", "mismatch")
PREF_CUES = re.compile(r"\byou (?:prefer|are an?|lean|learn best)|\byour (?:\w+ )?(?:preference|learning style is)|"
                       r"\bas an? \w+ learner", re.I)
CONTENT_CUES = re.compile(r"\b(topic|topics|covers|cover|includes|module|modules|lab|labs|project|projects|"
                          r"assignment|assignments|unit|units|lecture|lectures)\b", re.I)
STOP = set("the a an and or of to in on for with this that your you is are be as by it its from at which will can "
           "course courses student students learning style styles fit fits topic topics include includes covers "
           "such like also these those through using use".split())
HEDGE = re.compile(r"\b(not|no|unavailable|unknown|unclear|unspecified|check|verify|confirm)\b", re.I)
MODALITY_WORDS = {"lab", "labs", "project", "projects", "programming", "visualization", "diagram", "diagrams",
                  "simulation", "lecture", "lectures", "assignment", "assignments", "quiz", "midterm", "presentation"}
NUM = re.compile(r"[-+]?\d*\.\d+")


def _sentences(text: str) -> List[str]:
    text = re.sub(r"(?<=\d)\.(?=\s+\d+\.\s)", ". ", str(text or ""))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 3]


def _words(s: str) -> set:
    toks = re.findall(r"[a-z][a-z\-]{2,}", s.lower())
    toks += [p for t in toks if "-" in t for p in t.split("-") if len(p) > 2]     # 'project-based' -> 'project'
    return {w for w in toks if w not in STOP}


def _num_ok(tok: str, refs: Iterable[float]) -> bool:
    v = float(tok)
    dec = len(tok.split(".")[1]) if "." in tok else 0
    tol = 0.5 * 10 ** (-dec) + 1e-9
    for r in refs:
        if abs(v - r) <= tol:
            return True
        if not tok.startswith(("+", "-")) and abs(v - abs(r)) <= tol:   # "an impact of 0.012" for -0.012 is
            return True                                                 # checked by direction, not here
    return False


def reference_numbers(best: Dict, extra_text: str = "") -> List[float]:
    refs = []
    for k in ("ite", "base_grade", "predicted_grade", "fit_score"):
        if best.get(k) is not None:
            refs.append(float(best[k]))
    for v in best.get("ite_ci") or []:
        refs.append(float(v))
    for v in (best.get("impact_parts") or {}).values():
        refs.append(float(v))
    for v in (best.get("matches") or {}).values():
        refs.append(float(v))
    refs += [float(t) for t in NUM.findall(extra_text or "")]   # numbers given to the LLM in the prompt
    return refs


def check_explanation(text: str, best_course: str, best: Dict, profile: Dict[str, float],
                      graph_facts: Optional[List[str]] = None, prompt_text: str = "",
                      allowed_courses: Optional[List[str]] = None) -> Dict:
    graph_facts = graph_facts or []
    fact_words = [_words(f) for f in graph_facts]
    refs = reference_numbers(best, prompt_text)
    parts = best.get("impact_parts") or {}
    allowed = set(allowed_courses or []) | {best_course}
    claims = []
    sents = _sentences(text)
    for i, s in enumerate(sents):
        low = s.lower()
        # numbers (skip percentages such as "95%" and list markers such as "1.")
        for tok in NUM.findall(s):
            if re.search(re.escape(tok) + r"\s*%", s):
                continue
            claims.append({"sentence": i, "type": "number", "claim": tok,
                           "label": "supported" if _num_ok(tok, refs) else "contradicted"})
        # recommendation
        if re.search(r"\brecommend", low):
            short = best_course.split(" - ")[-1].lower()
            if best_course.lower() in low or short in low:
                claims.append({"sentence": i, "type": "recommend", "claim": best_course, "label": "supported"})
            else:
                named = [c for c in allowed if c.lower() in low or c.split(" - ")[-1].lower() in low]
                if not named and re.search(r"\b[A-Z]{2,4}\s?\d{3}\b", s):
                    claims.append({"sentence": i, "type": "recommend", "claim": s[:80], "label": "contradicted"})
        # stated learning preference
        if PREF_CUES.search(s):
            for w, (key, side) in POLES.items():
                if re.search(rf"\b{w}\b", low) and key in profile:
                    ok = (float(profile[key]) > 0.5) == side
                    claims.append({"sentence": i, "type": "preference", "claim": w,
                                   "label": "supported" if ok else "contradicted"})
        # direction of a course feature on the predicted grade
        up, down = any(w in low for w in UP), any(w in low for w in DOWN)
        if up != down and ("grade" in low or "impact" in low):
            for feat, words in FEATURE_WORDS.items():
                if feat in parts and any(re.search(rf"\b{re.escape(w)}\b", low) for w in words):
                    ok = (parts[feat] > 0) == up
                    claims.append({"sentence": i, "type": "direction", "claim": f"{feat} {'up' if up else 'down'}",
                                   "label": "supported" if ok else "contradicted"})
        # course-content claim
        # (sentences that only say information is missing or should be checked make no content claim)
        if CONTENT_CUES.search(s) and graph_facts and not HEDGE.search(s):
            sw = _words(s)
            ov = [sw & fw for fw in fact_words]
            hit = max((len(o) for o in ov), default=0)
            mod_hit = any(o & MODALITY_WORDS for o in ov)          # 'project-based work' vs '... delivered via project'
            claims.append({"sentence": i, "type": "content", "claim": s[:80],
                           "label": "supported" if hit >= 2 or mod_hit else "not_found"})
    n = {k: sum(c["label"] == k for c in claims) for k in ("supported", "contradicted", "not_found")}
    scored = sum(n.values())
    return {"n_sentences": len(sents), "n_claims": scored,
            "sentences_with_claims": len({c["sentence"] for c in claims}),
            **n, "faithfulness": (n["supported"] / scored) if scored else None,
            "hallucination_rate": ((n["contradicted"] + n["not_found"]) / scored) if scored else None,
            "claims": claims}


LAST_FAITHFULNESS: Dict = {}
LOG_PATH = os.environ.get("COGNET_FAITH_LOG", os.path.join("logs", "faithfulness.jsonl"))


def log_result(result: Dict, best_course: str, source: str) -> None:
    """Keep the latest result for the report and append a one-line summary for aggregate tables."""
    LAST_FAITHFULNESS.clear()
    LAST_FAITHFULNESS.update(result, course=best_course, source=source)
    try:
        os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "course": best_course,
                                 "source": source, **{k: v for k, v in result.items() if k != "claims"}}) + "\n")
    except OSError:
        pass
