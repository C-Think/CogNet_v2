"""
get_comparative_analysis  --  upgraded SECTION 10.

Differences from the 2 Dec version
  * learned multi-treatment effects (C_vis, C_prac, C_struct) with FSLSM effect modification
  * no hand-set 0.3/0.2/0.1 "legacy" formula; baseline grade comes from the fitted outcome model
  * courses are ranked on the LOWER confidence bound; if intervals overlap, the app says so and
    falls back to FSLSM alignment (theory-based) instead of pretending the data separates them
  * held-out R-score, placebo test and matching-hypothesis test are computed once and cached
Return contract is unchanged: (best_course, results, explanation, df).
"""
import json

from cognet.faithfulness import check_explanation, log_result
import re
import os
from typing import Dict, Optional

import numpy as np
import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from cognet.causal.match import style_match, set_struct_polarity_from_model
import cognet.causal.match as _match
from cognet.causal.advisor import CausalAdvisor, T_COLS, X_COLS, train_test_report
from cognet.config import DATA_PATH
from cognet.dataprep import load_and_clean, real_only
from cognet.graph.store import graph_retrieve, graph_features
from cognet.sources import detect_course_source, get_course_content_comparison, get_learning_resources
from cognet.utils import safe_llm_call


# Tie-break among statistically tied courses: "model" (personalised causal estimate; default when matching is
# supported by the data) or "style_fit" (theory-based 1 - |student - course| similarity, always).
TIE_BREAK = "model"


HOLDOUT_SPLITS = 6


@st.cache_resource(show_spinner="Fitting the causal model and checking it on 6 held-out splits (first run only, "
                                "about a minute)...")
def _fit_models(path: str, mtime: float, real_only_flag: bool):
    df, diag = load_and_clean(path)
    if real_only_flag:
        df = real_only(df)
    model = CausalAdvisor(n_estimators=100).fit(df)
    # Held-out metrics over HOLDOUT_SPLITS random student-level splits (mean, min, max): one split can be lucky
    # (seed 0 gave R2 41.3% while the six-split mean is about 35%), so the app reports what the paper reports.
    reps = [train_test_report(df, seed=s, n_estimators=100) for s in range(HOLDOUT_SPLITS)]
    keys = ("R_score_vs_zero_effect", "R_score_vs_constant_effect", "R2_outcome_with_course_effects")
    holdout = {k: float(np.mean([r[k] for r in reps])) for k in keys}
    holdout["range"] = {k: (float(min(r[k] for r in reps)), float(max(r[k] for r in reps))) for k in keys}
    holdout["n_splits"] = len(reps)
    holdout["fixed"] = {k: float(reps[0][k]) for k in keys}      # seed 0: the app's fixed test split
    placebo = model.permutation_refutation(n_perm=300)
    matching = model.matching_tests()
    return df, diag, model, holdout, placebo, matching


def get_comparative_analysis(profile, course_features, llm, student_country="Pakistan",
                             student_university=None, prior_gpa: Optional[float] = None,
                             use_real_only: bool = False, graph_store=None):
    if not os.path.exists(DATA_PATH):
        st.error(f"Dataset not found at {DATA_PATH}.")
        st.stop()
    try:
        df, diag, model, holdout, placebo, matching = _fit_models(
            DATA_PATH, os.path.getmtime(DATA_PATH), bool(use_real_only))
    except Exception as e:
        st.error(f"Could not fit the causal model: {e}")
        st.stop()
    set_struct_polarity_from_model(model)

    # ---------- diagnostics ----------
    with st.expander("🔍 Dataset Diagnostic Information", expanded=False):
        st.write(f"**Rows**: {diag['original_len']} → **{len(df)}** used "
                 f"({diag['header_rows_dropped']} stray header rows, {diag['duplicates_dropped']} duplicates, "
                 f"{diag['nan_rows_dropped']} NaN rows removed)")
        st.write(f"- Universities: {diag['university_variants']} spellings → {diag['university_canonical']} "
                 f"distinct; largest institution = {diag['top_university_share']:.0%} of rows")
        st.write(f"- Rows from batch-style Student_IDs (≥20 rows/ID): {diag['rows_in_batch_ids']}")
        st.write(f"- `is_real` column available: {diag['is_real_available']}"
                 + ("  (using real-only rows)" if use_real_only else ""))
        for c in T_COLS:
            st.write(f"- `{c}` range {df[c].min():.3f}–{df[c].max():.3f}, std {df[c].std():.3f}")
        st.write(f"- `final_grade` mean {df['final_grade'].mean():.3f}, std {df['final_grade'].std():.3f}")
        if diag["top_university_share"] > 0.5:
            st.warning("More than half of the rows come from one institution: report this as a "
                       "generalisability limit.")
        if not diag["is_real_available"]:
            st.info("No `is_real` column: results use ALL rows. Add it to report real-only results.")

    x = np.array([profile[c] for c in X_COLS])
    r_zero = holdout["R_score_vs_zero_effect"]
    r_const = holdout["R_score_vs_constant_effect"]
    r2_out = holdout["R2_outcome_with_course_effects"]
    joint_p = float(matching.iloc[-1]["p_two_sided"])
    equiv = model.equivalence_tests(delta=0.10)
    ruled_out = bool(equiv.iloc[:, -1].all())
    c1, c2, c3 = st.columns(3)
    rng_ = holdout["range"]
    r2_lo, r2_hi = rng_["R2_outcome_with_course_effects"]
    rz_lo, rz_hi = rng_["R_score_vs_zero_effect"]
    fx = holdout["fixed"]
    c1.metric("Grade model R² (held-out students)", f"{fx['R2_outcome_with_course_effects']:.1%}",
              help="Fixed test split (seed 0, 20% of students held out). Below: mean and range over "
                   f"{holdout['n_splits']} random student-level splits.")
    c1.caption(f"fixed split · mean of {holdout['n_splits']} splits {r2_out:.1%} (range {r2_lo:.1%}–{r2_hi:.1%})")
    c2.metric("Added by course features (R-score)", f"{fx['R_score_vs_zero_effect']:+.3f}",
              help="Fixed test split (seed 0). Below: mean and range over random student-level splits.")
    c2.caption(f"fixed split · mean of {holdout['n_splits']} splits {r_zero:+.3f} (range {rz_lo:+.3f} to {rz_hi:+.3f})")
    fmt_p = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
    c3.metric("Style-matching effect (joint p)", fmt_p(joint_p))
    if not getattr(model, "use_gamma_", True):
        st.caption("Course effects are not personalised by learning style: cross-validation found no out-of-sample "
                   "gain from doing so, so the same course effects apply to every profile.")
    tau_all = model.coef_table()
    effects_detected = bool(placebo["perm_p"] < 0.05 and (tau_all.loc[[f"beta[{t}]" for t in T_COLS], "p"] < 0.05).any())
    matching_supported = bool(joint_p < 0.05)
    if effects_detected:
        st.success(f"Course-content effects are detected: shuffled-treatment placebo p = {fmt_p(placebo['perm_p'])}, "
                   f"held-out R-score {r_zero:+.3f} (mean of {holdout['n_splits']} splits, range {rz_lo:+.3f} to {rz_hi:+.3f}; "
                   f"constant-effect model {r_const:+.3f}). "
                   + ("Learning-style matching changes these effects (joint p = " + fmt_p(joint_p) + ")."
                      if matching_supported else "No evidence that learning-style matching changes them."))
    elif ruled_out:
        st.info("How to read this: your predicted grade is driven mainly by prior GPA and your own learning-style "
                f"scores (the model explains about {r2_out:.0%} of grade variation on held-out students). Differences "
                "between courses in visual, practical or structured content change the expected grade by less than "
                "±0.02 per 0.2 difference (larger effects are statistically ruled out), so course impacts are shown "
                "with intervals and courses are only ranked on them when the intervals separate.")
    else:
        st.warning("Course-content effects are neither detected nor ruled out (held-out R-score "
                   f"{r_zero:+.3f}). Treat course impacts as uncertain.")
    st.caption(f"Structured-course polarity used for style fit: {_match.STRUCT_POLARITY} ({_match.POLARITY_SOURCE}).")
    tau = model.tau(x)
    st.caption("Estimated effect on final grade of +1.0 in each course feature (this profile): "
               + " | ".join(f"{t}: {tau.loc[t, 'tau']:+.3f} [{tau.loc[t, 'lo']:+.3f}, {tau.loc[t, 'hi']:+.3f}]"
                            for t in T_COLS)
               + f" | placebo p = {fmt_p(placebo['perm_p'])} | FSLSM-modification joint p = {fmt_p(joint_p)}")

    # ---------- per-course estimates ----------
    ref = dict(zip(T_COLS, model.tbar_))
    base = model.baseline_grade(x, prior_gpa)
    def _feat_sd(f):
        # 3 LLM votes: range / 1.693 estimates the SD (d2 constant, n = 3). Curated/semantic features have no votes,
        # so they get a conservative default. Tune DEFAULT_FEATURE_SD after a test-retest check of the extractor.
        spread = f.get("spread") or {}
        if spread:
            return {t: max(0.03, float(spread.get(t, 0.0)) / 1.693) for t in T_COLS}
        return {t: 0.10 for t in T_COLS}
    results, feats_clean = {}, {}
    for cname, feats in course_features.items():
        cf = {t: float(feats.get(t, 0.5)) for t in T_COLS}
        feats_clean[cname] = cf
        impact, lo, hi = model.impact(x, cf, feature_sd=_feat_sd(feats))   # same uncertainty as the ranking test
        parts = {t: float(tau.loc[t, "tau"] * (cf[t] - ref[t])) for t in T_COLS}
        sm = style_match(profile, cf)
        fit = sm["overall"]
        src_url = feats.get("source_url", "Unknown")
        src_type, src_label = detect_course_source(src_url, student_country, student_university, feats.get("source_tier", ""))
        results[cname] = {
            "ite": impact, "ite_ci": (lo, hi), "impact_parts": parts,
            "cate": {t: float(tau.loc[t, "tau"]) for t in T_COLS},
            "fit_score": fit, "base_grade": base,
            "predicted_grade": float(np.clip(base + impact, 0, 1)),
            "C_vis": cf["C_vis"], "C_prac": cf["C_prac"], "C_struct": cf["C_struct"],
            "credit_hours": feats.get("credit_hours", "Unknown"),
            "source_type": src_type, "source_label": src_label, "source_url": src_url, "source_tier": feats.get("source_tier", ""),
            "rscore": r_zero, "r2_outcome": r2_out,
            "rscore_range": (rz_lo, rz_hi), "r2_range": (r2_lo, r2_hi), "n_splits": holdout["n_splits"],
            "rscore_fixed": fx["R_score_vs_zero_effect"], "r2_fixed": fx["R2_outcome_with_course_effects"],
            "outcome_learner": getattr(model, "outcome_learner_", "gbm"),
            "matches": {k: v for k, v in sm.items() if k != "overall"},
        }

    # ---------- recommendation ----------
    # courses with no evidence (floor features or semantic guess) must not win the recommendation
    def _has_evidence(c):
        f = course_features[c]
        return f.get("source_tier") != "semantic" and not f.get("no_signal")
    elig = [c for c in results if _has_evidence(c)]
    pool = elig if elig else list(results)
    for c in results:
        results[c]["has_evidence"] = c in elig
    feat_sd = {c: _feat_sd(course_features[c]) for c in course_features}
    table, distinguishable = model.recommend(profile, {c: feats_clean[c] for c in pool}, feature_sd=feat_sd)
    if len(results) == 1 or len(pool) == 1:
        best_course, basis = pool[0], "single" if len(results) == 1 else "evidence_only"
    elif distinguishable:
        best_course, basis = str(table.loc[0, "course"]), "causal"
    else:
        # Style fit only breaks ties among courses NOT significantly worse than the top course. Before this, a course
        # with a clearly lower predicted impact could win on style fit alone (Student_51: +0.0006 beat +0.0475).
        tied = [str(c) for c in table.loc[table["tied_with_best"], "course"]]
        # When the data SUPPORT learning-style matching (joint p < 0.05 and personalised effects selected), the model's
        # personalised impact already is the data-driven style fit, so it breaks the tie. The theory heuristic
        # (1 - |student - course|) is used only when the data do not support matching; otherwise the two can
        # disagree (Student_52: a low-visual course 'matched' a verbal student, while the model says more visual
        # content raises that student's grade).
        if TIE_BREAK == "model" and matching_supported and getattr(model, "use_gamma_", False):
            best_course, basis = max(tied, key=lambda c: results[c]["ite"]), "model_tied"
        else:
            best_course, basis = max(tied, key=lambda c: results[c]["fit_score"]), "fslsm_fit"
        for c in results:
            results[c]["tied_with_best"] = c in tied
    try:
        for _, _r in table.iterrows():
            if str(_r["course"]) in results:
                results[str(_r["course"])]["p_vs_best"] = float(_r["p_vs_best"])
    except Exception:
        pass
    for c in results:
        results[c]["basis"] = basis
        results[c]["distinguishable"] = distinguishable
    best = results[best_course]
    bf = course_features[best_course]

    def describe(f):
        v, p, s = f.get("C_vis", .5), f.get("C_prac", .5), f.get("C_struct", .5)
        nat = ("practical-heavy (hands-on, lab-based)" if p > .7 else
               "visual-heavy (theory with diagrams, visual aids)" if v > .7 else
               "structured (well-organised, step-by-step)" if s > .7 else "balanced in content delivery")
        cr = f.get("credit_hours", "Unknown")
        crs = str(cr).strip()
        lab_txt = ("with a lab component" if crs.endswith("+1") else
                   "without a separate lab credit" if re.fullmatch(r"\d+\s*\+\s*0", crs) else
                   "lab component not specified")
        return nat, lab_txt, cr

    nat, lab, cred = describe(bf)
    if graph_store is not None and not lab.startswith("with a lab"):
        try:   # credit hours like "3+0" come from a drafted outline; lab/programming modalities in the graph override it
            hands = any(set(graph_store.modalities(t)) & {"lab", "programming", "hands-on", "practical", "workshop"}
                        for t in graph_store.topics(best_course))
            hands |= any("lab" in str(a).lower() for a in graph_store.assessments(best_course))
            if hands:
                lab = "with lab or programming work listed in the course graph (credit hours do not show a separate lab)"
        except Exception:
            pass
    lo, hi = best["ite_ci"]
    parts_txt = ", ".join(f"{k} {v:+.4f}" for k, v in best["impact_parts"].items())
    breakdown = (f"1. Baseline grade (from your learning profile and prior GPA, before any course effect) = "
                 f"{best['base_grade']:.3f}. "
                 f"2. Estimated course impact versus the average course in the dataset = {best['ite']:+.4f} "
                 f"(95% interval {lo:+.4f} to {hi:+.4f}; parts: {parts_txt}). "
                 f"3. Predicted grade = {best['predicted_grade']:.3f}.")
    if basis == "causal":
        r0 = table.loc[0]
        note = (f"The estimated grade impacts separate this course from the next best "
                f"(difference {r0.diff_vs_next:+.4f}, paired test p = {fmt_p(r0.diff_p)}, including syllabus-extraction "
                f"noise), so the recommendation follows expected grade.")
    elif basis == "single":
        note = "Only one course was entered, so no comparison was possible."
    elif basis == "evidence_only":
        note = ("Only one course had usable course-content evidence; the others had no evidence about how they are "
                "taught, so they were not eligible to be recommended.")
    elif basis == "model_tied":
        _excl = [str(c) for c in table.loc[~table["tied_with_best"], "course"]]
        note = (f"{best_course} has the highest predicted grade impact for your profile, which already includes the "
                f"learning-style matching learned from the data (joint p = {fmt_p(joint_p)}). However, the difference from "
                f"the next course is not statistically clear (paired test p = {fmt_p(float(table.loc[0, 'diff_p']))}), "
                f"so {', '.join(c for c in tied if c != best_course) or 'the other courses'} are reasonable alternatives "
                f"and course content should guide the final choice. "
                + (f"Excluded because their predicted impact is clearly lower: {', '.join(_excl)}." if _excl else ""))
    else:
        _excl = [str(c) for c in table.loc[~table["tied_with_best"], "course"]]
        note = (f"The data do not separate the top courses on expected grade (paired difference test p = "
                f"{fmt_p(float(table.loc[0, 'diff_p']))}). Among the courses that are statistically tied with the best "
                f"one ({', '.join(tied)}), the recommendation uses how well each course matches your learning-style "
                f"profile. "
                + (f"Excluded because their predicted impact is clearly lower: {', '.join(_excl)}. " if _excl else "")
                + (f"In this dataset, learning-style matching does change course effects (joint p = {fmt_p(joint_p)})."
                   if matching_supported else
                   f"This is a theory-based criterion: in this dataset the evidence that learning-style matching "
                   f"changes grades is weak (joint p = {fmt_p(joint_p)})."))
    profile_text = (f"Visual: {profile['visual']:.2f}, Sensing: {profile['sensing']:.2f}, "
                    f"Active: {profile['active']:.2f}, Global: {profile['global']:.2f}")
    graph_facts = []
    if graph_store is not None:
        try:
            graph_facts = graph_retrieve(graph_store, best_course, profile, top_k=8)
        except Exception:
            graph_facts = []
    graph_text = ("\n".join(f"- {g}" for g in graph_facts)) if graph_facts else "none available"
    pos_poles = [k for k, v in best["impact_parts"].items() if v > 0]
    neg_poles = [k for k, v in best["impact_parts"].items() if v <= 0]
    pole_rule = (f"Course features that RAISE this student's predicted grade: {', '.join(pos_poles) or 'none'}. "
                 f"Features that LOWER it: {', '.join(neg_poles) or 'none'} (C_vis = visual, C_prac = practical, "
                 f"C_struct = structured). Only credit the course for fitting a preference listed as raising the grade; "
                 f"name a lowering feature as a possible mismatch. Style match per pole: "
                 + ", ".join(f"{k} {v:.2f}" for k, v in best["matches"].items()) + ". "
                 + "The student's actual leanings are: "
                 + ", ".join((a if profile[k] > 0.5 else b) + f" ({max(profile[k], 1 - profile[k]):.2f})"
                             for a, b, k in (("visual", "verbal", "visual"), ("sensing", "intuitive", "sensing"),
                                             ("active", "reflective", "active"), ("global", "sequential", "global")))
                 + ". Each course feature serves one pole: C_vis -> visual, C_prac -> sensing, C_struct -> "
                 + f"{_match.STRUCT_POLARITY} (structured-course polarity from {_match.POLARITY_SOURCE}). "
                 + "So the features that MATCH this student's leanings are: "
                 + (", ".join(f for f, ok in (("visual (C_vis)", profile["visual"] > 0.5),
                                               ("practical (C_prac)", profile["sensing"] > 0.5),
                                               ("structured (C_struct)", (profile["global"] > 0.5) ==
                                                (_match.STRUCT_POLARITY == "global"))) if ok) or "none")
                 + ". Never call a pole the student's preference unless it is in this list; a feature can raise the "
                   "predicted grade without matching a preference, so say 'is associated with a higher predicted grade "
                   "for you' instead.")
    comp = get_course_content_comparison(best_course, best["source_type"], bf)
    resources = get_learning_resources(best_course)
    res_text = "\n".join(f"- {p}: {', '.join(c)}" for p, c in resources.items())

    try:
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=(
                f"You are a learning analytics advisor. Recommended course: '{best_course}' "
                f"(basis: {basis}). Student profile: {profile_text}. Course: credits {cred}, {nat}, {lab}. "
                f"Source: {best['source_label']}.\n\nHONEST SUMMARY OF THE EVIDENCE:\n{note}\n\n"
                f"LOGICAL BREAKDOWN:\n{breakdown}\n\nPOLE RULE: {pole_rule}\n\nCOURSE KNOWLEDGE GRAPH (facts retrieved by attention, most relevant first):\n{graph_text}\n\nContent comparison: {json.dumps(comp)}\n"
                f"Resources:\n{res_text}\n\n"
                "Write a clear, layman-friendly explanation (6-8 sentences). If graph facts are given, name two or three specific topics or delivery modes from them that fit this student's learning style. Do not use the words ITE or CATE; "
                "say 'predicted grade impact'. Include the logical breakdown so the student sees how the grade "
                "was computed. Describe the size of the impact relative to its interval exactly as the HONEST SUMMARY "
                "says (do not call it small or weak unless the summary does), and say that course content fit "
                "matters as well as the number. Do not overstate certainty. "
                "Be encouraging and transparent. Do not use markdown or asterisks.")),
            HumanMessage(content=f"Results: {json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('ite','ite_ci','predicted_grade','fit_score')} for k, v in results.items()}, default=float)}")])
        final_exp = safe_llm_call(prompt | llm | StrOutputParser(), {})
        _exp_source = "llm"
    except Exception:
        _exp_source = "fallback"
        final_exp = (f"{best_course} is recommended. {note} The course is {nat} and {lab}, fitting your profile "
                     f"({profile_text}). {breakdown}" + (f" Relevant course content: {'; '.join(graph_facts[:3])}." if graph_facts else ""))
    try:
        _faith = check_explanation(final_exp, best_course, best, profile, graph_facts,
                                   prompt_text=f"{note} {breakdown}",
                                   allowed_courses=[str(c) for c in table["course"]])
        log_result(_faith, best_course, _exp_source)
    except Exception:
        pass
    return best_course, results, final_exp, df
