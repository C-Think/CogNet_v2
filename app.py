"""CogNet Advisor - Streamlit entry point (SECTION 13).   Run:  streamlit run app.py"""
import os
import pandas as pd
import re
import streamlit as st
import streamlit.components.v1 as components
from langchain_openai import OpenAIEmbeddings
from cognet.causal.analysis import get_comparative_analysis
from cognet.config import DATA_PATH, LOGO_PATH, build_llm, check_password, clear_api_key, load_api_key, save_api_key
from cognet.evaluation import cached_cv
from cognet.fslsm import FSLSMAgent, FSLSM_QUESTIONS, extract_options
from cognet.graph.store import graph_features, graph_retrieve
from cognet.rag.preparer import BackgroundRAGPreparer
from cognet.reasoning import generate_comparative_cognitive_graph
from cognet.report import generate_pdf_report
from cognet.sources import clean_source_url, describe_source, get_learning_resources
from cognet.graph.store import triples_table
from cognet.dataprep import real_flag_info
from cognet.causal.match import style_match
@st.cache_data(show_spinner=False)
def _real_info(path, mtime):                      # keyed on mtime: a replaced file is re-read
    return real_flag_info(path)


from cognet.viz_graph import (cognitive_spec, draw_multi_course_overlay, graphrag_spec, render_html, render_static)


# SECTION 13: MAIN APP
def main():
    st.set_page_config(page_title="CogNet Advisor", layout="wide")

    if not check_password():
        st.stop()

    logo_exists = LOGO_PATH and os.path.exists(LOGO_PATH)
    c1, c2 = st.columns([1, 5])
    with c1:
        if logo_exists:
            st.image(LOGO_PATH, width=120)
    with c2:
        st.title("CogNet Advisor")
        st.markdown("*Cognitive Graph-Based Personalized Course Recommendation System using FSLSM*")

    with st.sidebar:
        st.header("API Key")
        saved = load_api_key()
        if saved:
            st.success("API key loaded.")
            if st.button("Clear saved API key"):
                clear_api_key()
                st.rerun()
            api_key = saved
        else:
            api_key = st.text_input("OpenAI API Key", type="password")
            remember = st.checkbox("Remember my API key")
            if api_key and remember:
                save_api_key(api_key)
                st.success("Key saved.")
        if not api_key:
            st.warning("Please enter your OpenAI API key.")
            st.stop()
        os.environ["OPENAI_API_KEY"] = api_key

        st.header("Student Profile")
        name = st.text_input("Name", "Student")
        country = st.selectbox("Country", ["Pakistan", "USA", "UK", "Canada", "Australia",
                                          "Germany", "France", "India", "China", "Japan",
                                          "South Korea", "Singapore", "Malaysia", "UAE",
                                          "Saudi Arabia", "Egypt", "South Africa", "Brazil",
                                          "Mexico", "Italy", "Spain", "Netherlands",
                                          "Sweden", "Norway", "Russia", "Other"])
        degree = st.selectbox("Degree", ["BS Computer Science", "BS Artificial Intelligence",
                                        "BS Software Engineering", "BS Data Science",
                                        "BS Cybersecurity", "MS Computer Science",
                                        "MS Data Science", "MS Artificial Intelligence",
                                        "PhD Computer Science", "BBA", "MBA", "Other"])
        semester = st.selectbox("Year of study", ["1st year", "2nd year", "3rd year", "4th year", "Graduate"], index=2)
        university = st.text_input("University (optional)")
        prior_gpa = st.number_input("Prior GPA (0-4)", min_value=0.0, max_value=4.0, value=3.0, step=0.1)
        _ri = _real_info(DATA_PATH, os.path.getmtime(DATA_PATH))
        if _ri["available"]:
            use_real_only = st.checkbox(f"Use real-student rows only ({_ri['n_real']:,} of {_ri['n_total']:,} rows are tagged real)", value=True)
        else:
            use_real_only = False
            st.caption(f"All {_ri['n_total']:,} rows are used: {_ri['reason']}.")
        st.caption(f"Data file: {os.path.relpath(DATA_PATH, os.path.dirname(os.path.abspath(__file__)))}")
        try:
            from cognet.rag.preparer import BackgroundRAGPreparer as _P
            _keyed = [n for n in ("TAVILY_API_KEY", "SERPER_API_KEY", "BRAVE_API_KEY", "SERPAPI_API_KEY") if _P._secret(n)]
            st.caption("Code build 2026-12-07 | web search: " + (_keyed[0].replace("_API_KEY", "").title() if _keyed else "no key"))
        except Exception:
            st.caption("Code build: older (keyed search not installed)")

        st.header("Courses")
        course1 = st.text_input("Course 1", "Artificial Intelligence")
        course2 = st.text_input("Course 2", "Computer Networks")
        course3 = st.text_input("Course 3", "Data Science")
        courses = [c for c in [course1, course2, course3] if c.strip()]
        provided = {}
        with st.expander("Optional: give your own syllabus (most reliable)"):
            st.caption("Web search is often blocked on cloud hosts. A syllabus you provide is used first and "
                       "is marked as verified in the report.")
            for _i, _c in enumerate(courses):
                _up = st.file_uploader(f"{_c}: PDF or text", type=["pdf", "txt", "md"], key=f"syl_up_{_i}")
                _url = st.text_input(f"{_c}: or syllabus URL", key=f"syl_url_{_i}")
                _p = {}
                if _up is not None:
                    _b = _up.getvalue()
                    if _up.name.lower().endswith(".pdf"):
                        _p["pdf_bytes"] = _b
                    else:
                        _p["text"] = _b.decode("utf-8", errors="ignore")
                if _url.strip():
                    _p["url"] = _url.strip()
                if _p:
                    provided[_c] = _p
        if not courses:
            st.warning("Please enter at least one course.")
            st.stop()
        if st.button("Start Assessment", type="primary"):
            st.session_state["start_assessment"] = True

    llm, active_model = build_llm()
    st.sidebar.caption(f"🧠 Active model: `{active_model}`")
    embeddings = OpenAIEmbeddings()

    for k, v in [("start_assessment", False), ("answers", []),
                 ("agent", FSLSMAgent(llm)), ("profile", None),
                 ("course_features", None), ("comparison_results", None),
                 ("best_course", None), ("explanation", None), ("cg", None),
                 ("analysis_started", False), ("simple_fig", None),
                 ("pdf_buffer", None), ("rag_log", [])]:
        if k not in st.session_state:
            st.session_state[k] = v

    if st.session_state.start_assessment and st.session_state.profile is None:
        st.subheader("FSLSM Questionnaire")
        st.markdown("Please answer all 44 questions below.")
        answers = {}
        with st.form(key="fslsm_form"):
            for idx, (qt, dim, pole) in enumerate(FSLSM_QUESTIONS):
                oa, ob = extract_options(qt)
                clean = re.sub(r'\s*\(a\)\s*.*?\s*\(b\)\s*.*', '', qt).strip()
                choice = st.radio(f"Q{idx+1}: {clean}",
                                  [f"(a) {oa}", f"(b) {ob}"],
                                  key=f"q_{idx}", index=None)
                answers[idx] = choice
            sub = st.form_submit_button("Submit All Answers")
        if sub:
            if any(answers.get(i) is None for i in range(len(FSLSM_QUESTIONS))):
                st.warning("Please answer all questions.")
            else:
                for idx, (_, dim, pole) in enumerate(FSLSM_QUESTIONS):
                    sel = "a" if answers[idx].startswith("(a)") else "b"
                    d = 1 if sel == pole else -1
                    st.session_state.answers.append((dim, d))
                st.session_state.agent.answers = st.session_state.answers
                st.session_state.profile = st.session_state.agent.compute_profile()
                st.success("Assessment complete!")
                if st.button("Analyze"):
                    st.session_state.analysis_started = True
                    st.rerun()
    else:
        if st.session_state.profile is not None and st.session_state.best_course is not None:
            st.header("Results")
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                st.subheader("Learning Style Profile")
                for k in ['visual', 'sensing', 'active', 'global']:
                    st.write(f"**{k.title()}**: {st.session_state.profile[k]:.3f}")
            with cc2:
                st.subheader(" ")
                for k in ['verbal', 'intuitive', 'reflective', 'sequential']:
                    st.write(f"**{k.title()}**: {st.session_state.profile[k]:.3f}")
            with cc3:
                st.subheader("Recommended Course")
                st.success(f"**{st.session_state.best_course}**")
                d = st.session_state.comparison_results[st.session_state.best_course]
                st.write(f"Causal Impact: {d['ite']:+.4f}")
                st.write(f"Predicted Grade: {d['predicted_grade']:.3f}")
                if d.get('rscore') is not None:
                    st.metric("Held-out R-score", f"{d['rscore']:+.4f}",
                              help="Share of grade variation that the course features explain beyond a student's own profile, "
                                   "measured on held-out students. About 0 means course features do not measurably change grades.")

            st.subheader("Learning Style Match (Primary Poles)")
            bf = st.session_state.course_features[st.session_state.best_course]
            _sm = style_match(st.session_state.profile, bf)
            _pr = st.session_state.profile
            match_df = pd.DataFrame([
                {"FSLSM pole": "Visual", "Your score": f"{_pr['visual']:.2f}", "Course feature": "Visual intensity (C_vis)",
                 "Course value": f"{bf.get('C_vis', 0.5):.2f}", "Style match": f"{_sm['Visual']:.2f}"},
                {"FSLSM pole": "Sensing", "Your score": f"{_pr['sensing']:.2f}", "Course feature": "Practical content (C_prac)",
                 "Course value": f"{bf.get('C_prac', 0.5):.2f}", "Style match": f"{_sm['Sensing']:.2f}"},
                {"FSLSM pole": "Global", "Your score": f"{_pr['global']:.2f}", "Course feature": "Structure (C_struct)",
                 "Course value": f"{bf.get('C_struct', 0.5):.2f}", "Style match": f"{_sm['Global']:.2f}"},
                {"FSLSM pole": "Active", "Your score": f"{_pr['active']:.2f}", "Course feature": "not rated from syllabi",
                 "Course value": "0.50 (neutral)", "Style match": f"{_sm['Active']:.2f}"},
            ])
            st.caption("Style match = 1 - |your score - course value|: 1.00 means the course sits exactly where you do on that pole.")
            st.dataframe(match_df, use_container_width=True, hide_index=True)

            st.subheader("Comparative Impact Results")
            for c, dd in st.session_state.comparison_results.items():
                src_disp, pdf_status = describe_source(dd.get('source_url', ''), dd.get('source_tier', ''))
                iv = dd['ite']
                if abs(iv) < 1e-6: iv = 0.0
                st.write(f"**{c}**: Causal Impact = {iv:+.4f} "
                         f"(95% CI [{dd['ite_ci'][0]:+.3f}, {dd['ite_ci'][1]:+.3f}]), Grade = {dd['predicted_grade']:.3f} — "
                         f"Source: {src_disp} — {dd.get('source_label', '')} — Evidence: {pdf_status}")

            st.subheader("Master Causal Explanation")
            st.write(st.session_state.explanation)

            st.subheader("Suggested Learning Resources")
            for plat, cl in get_learning_resources(st.session_state.best_course).items():
                st.write(f"**{plat}:** {', '.join(cl)}")

            st.subheader("Model Validation: 5-Fold Cross-Validation")
            ds = DATA_PATH
            if os.path.exists(ds):
                with st.spinner("Running cross-validation..."):
                    try:
                        cvr = cached_cv(ds, os.path.getmtime(ds), None)
                        st.dataframe(cvr, use_container_width=True)
                        if st.checkbox("Also run grouped CV by Student_ID batch (slower)"):
                            st.dataframe(cached_cv(ds, os.path.getmtime(ds), "group_id"),
                                         use_container_width=True)
                    except Exception as e:
                        st.warning(f"CV error: {e}")
            else:
                st.warning("Dataset not found for CV.")

            if st.session_state.simple_fig is not None:
                st.subheader("Multi-Course Cognitive Overlay")
                st.pyplot(st.session_state.simple_fig)

            if st.session_state.cg:
                st.subheader("Comprehensive Cognitive Graph")
                st.caption("Node size = attention α · edge width/label = probability p · bold = recommended path")
                _spec = cognitive_spec(st.session_state.cg, st.session_state.comparison_results,
                                       st.session_state.profile)
                tab_s, tab_i = st.tabs(["Static figure", "Interactive (hover for details)"])
                with tab_s:
                    st.pyplot(render_static(_spec, f"Cognitive Graph: {name}"))
                with tab_i:
                    components.html(render_html(_spec, height=700), height=730, scrolling=False)

            with st.expander("Reasoning Trace"):
                for s in st.session_state.cg.reasoning_trace:
                    st.write(f"- {s}")

            st.subheader("Graph RAG: what the retriever walked")
            _store = st.session_state.get("graph_store")
            _gf = st.session_state.get("graph_facts") or {}
            if _store is None or not _gf:
                st.info("No course graph was built (disabled with COGNET_GRAPH=0, or no syllabus PDF was found "
                        "for these courses).")
            else:
                _c = st.selectbox("Course", list(_gf.keys()), key="grag_course")
                _gs = graphrag_spec(_store, _c, st.session_state.profile)
                if _gs is None:
                    st.info(f"No graph facts were extracted for {_c}.")
                else:
                    st.caption("Poles re-weight the edges; the retriever is a random walk that starts at the course. "
                               "Node size = attention α (visit probability) · edge label = transition probability p · "
                               "bold = retrieved into the LLM prompt · dark nodes = features computed from the graph.")
                    g_s, g_i = st.tabs(["Static figure", "Interactive (hover for details)"])
                    with g_s:
                        st.pyplot(render_static(_gs, f"Graph RAG: {_c}"))
                    with g_i:
                        components.html(render_html(_gs, height=720), height=750, scrolling=False)
                    st.markdown("**Entities and triples** (head – relation → tail, with transition probability p and flow = attention × p)")
                    _tt = pd.DataFrame(triples_table(_store, _c, st.session_state.profile, top_k=12))
                    st.dataframe(_tt, use_container_width=True, hide_index=True)
                    st.download_button("Download triples (CSV)", _tt.to_csv(index=False).encode("utf-8"),
                                       file_name=f"graph_triples_{_c}.csv", mime="text/csv")

            with st.expander("🔧 RAG Retrieval Log"):
                for entry in st.session_state.get("rag_log", []):
                    st.text(entry)

            cd, cr = st.columns([2, 1])
            with cd:
                if st.session_state.pdf_buffer is not None:
                    st.download_button("Download Full Report (PDF)",
                                       data=st.session_state.pdf_buffer,
                                       file_name=f"CogNet_Advisor_Report_{name}.pdf",
                                       mime="application/pdf", use_container_width=True)
                try:   # cloud disks are wiped on restart: let the researcher keep the faithfulness log
                    from cognet.faithfulness import LOG_PATH as _FLOG
                    if os.path.exists(_FLOG):
                        with open(_FLOG, "rb") as _fh:
                            st.download_button("Download faithfulness log (JSONL, all runs)", _fh.read(),
                                               file_name="faithfulness.jsonl", mime="application/json",
                                               use_container_width=True)
                except Exception:
                    pass
            with cr:
                if st.button("Start New Assessment", use_container_width=True):
                    for k in ["start_assessment", "profile", "course_features",
                              "comparison_results", "best_course", "explanation",
                              "cg", "analysis_started", "simple_fig", "pdf_buffer"]:
                        st.session_state[k] = None
                    st.session_state["answers"] = []
                    st.session_state["rag_log"] = []
                    st.session_state.agent.answers = []
                    st.rerun()
        elif st.session_state.profile is not None:
            if st.button("Run Full Analysis (this may take a few minutes)"):
                st.session_state.analysis_started = True
                st.rerun()

        if st.session_state.get("analysis_started", False) and st.session_state.best_course is None:
            with st.spinner("Fetching curriculum data and analyzing..."):
                prep = BackgroundRAGPreparer(llm, embeddings)
                prep.run(country, degree, courses, university if university else None, provided=provided)
                st.session_state.rag_log = prep.log
                cf = prep.course_features if prep.is_ready else {
                    c: {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.5,
                        "credit_hours": "Unknown", "source_url": "Fallback"} for c in courses
                }
                st.session_state.course_features = cf

                bc, crs, exp, _ = get_comparative_analysis(
                    st.session_state.profile, cf, llm,
                    student_country=country,
                    student_university=university if university else None,
                    prior_gpa=prior_gpa, use_real_only=use_real_only,
                    graph_store=prep.graph_store)
                st.session_state.best_course = bc
                st.session_state.comparison_results = crs
                st.session_state.explanation = exp

                sf = draw_multi_course_overlay(st.session_state.profile, cf, crs, name, best_course=bc)
                st.session_state.simple_fig = sf

                cg = generate_comparative_cognitive_graph(
                    student_name=name, profile=st.session_state.profile,
                    courses=courses, course_features=cf,
                    comparison_results=crs, best_course=bc,
                    country=country, degree=degree, semester=str(semester),
                    university=university if university else None,
                    n_steps=3, llm=llm, graph_store=prep.graph_store)
                st.session_state.cg = cg
                st.session_state.graph_store = prep.graph_store
                if prep.graph_store is not None:
                    st.session_state.graph_facts = {
                        c: {"features": graph_features(prep.graph_store, c),
                            "facts": graph_retrieve(prep.graph_store, c, st.session_state.profile)}
                        for c in courses}

                pb = generate_pdf_report(
                    st.session_state.profile, crs, exp, cg, sf,
                    name, country, degree, semester, university, courses, cf,
                    logo_path=LOGO_PATH if LOGO_PATH and os.path.exists(LOGO_PATH) else None,
                    graph_store=prep.graph_store, retrieval_log=list(prep.log))
                st.session_state.pdf_buffer = pb

                st.session_state.analysis_started = False
                st.rerun()


if __name__ == "__main__":
    main()
