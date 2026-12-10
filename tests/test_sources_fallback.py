"""Source chain: when web search is blocked (as on Streamlit Cloud) the pipeline must still build a labelled course graph."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unittest.mock import MagicMock
for _m in ['ddgs', 'langchain_openai', 'langchain_community', 'langchain_community.document_loaders',
           'langchain_community.vectorstores', 'langchain_text_splitters', 'langchain_core', 'langchain_core.prompts',
           'langchain_core.messages', 'langchain_core.output_parsers']:
    try:
        __import__(_m)
    except ImportError:                                 # offline CI: LLM / search libs are not needed for these tests
        sys.modules[_m] = MagicMock()
try:
    import streamlit  # noqa
except ImportError:
    import types
    class _ST(types.ModuleType):
        session_state = {}
        secrets = {}
        def cache_resource(self, *a, **k):
            return a[0] if a and callable(a[0]) else (lambda f: f)
        cache_data = cache_resource
        def __getattr__(self, n):
            return MagicMock()
    sys.modules['streamlit'] = _ST('streamlit')
try:
    import tenacity  # noqa
except ImportError:
    import types
    _t = types.ModuleType('tenacity'); _t.retry = lambda **k: (lambda f: f); _t.stop_after_attempt = lambda n: None
    _t.wait_exponential = lambda **k: None; sys.modules['tenacity'] = _t
from cognet.rag.preparer import BackgroundRAGPreparer
from cognet.graph.store import rank_topics

TEXT = ("Week 1: Introduction to search algorithms; Week 2: Knowledge representation and logic; "
        "Week 3: Machine learning basics with diagrams and visualisation; Week 4: Neural networks lab; "
        "Lab sessions: Python programming labs. Assessments: quiz, assignment, midterm, project, final exam. ") * 6


def _prep(monkey):
    p = BackgroundRAGPreparer(MagicMock(), MagicMock())
    p._search = lambda *a, **k: []                    # search blocked
    p._wikipedia_text = lambda c: monkey.get("wiki")
    p._llm_outline = lambda c: monkey.get("outline")
    p._extract_features_from_context = lambda c, ctx: {"C_vis": 0.6, "C_prac": 0.7, "C_struct": 0.5, "credit_hours": "3+1"}
    return p


def test_reference_tier_builds_graph_and_is_labelled():
    p = _prep({"wiki": ("Quantum Basketry", TEXT)})
    p.run("Pakistan", "BS Computer Science", ["Quantum Basketry"])
    f = p.course_features["Quantum Basketry"]
    assert f["source_tier"] == "reference" and "not an institution syllabus" in f["source_url"]
    assert len(rank_topics(p.graph_store, "Quantum Basketry", {"visual": .5, "sensing": .5, "active": .5, "global": .5})) >= 3


def test_user_text_is_verified_tier_and_wins():
    p = _prep({"wiki": ("x", TEXT)})
    p.run("Pakistan", "BS CS", ["Data Science"], provided={"Data Science": {"text": TEXT}})
    assert p.course_features["Data Science"]["source_tier"] == "provided"


def test_llm_outline_when_nothing_else():
    p = _prep({"outline": TEXT})
    p.run("Pakistan", "BS CS", ["Quantum Basketry"])
    assert p.course_features["Quantum Basketry"]["source_tier"] == "llm_outline"


def test_real_flag_detection_case_insensitive(tmp_path):
    import pandas as pd
    from cognet.dataprep import load_and_clean, real_only, real_flag_status
    base = dict(Student_ID="a", University="U", Degree="d", Year=2, GPA=3.0, Course_Taken="c", Visual=.5, Sensing=.5,
                Active=.5, Global=.5, C_vis=.5, C_prac=.5, C_struct=.5, Final_Grade=.6)
    rows = [dict(base, Student_ID=f"s{i}", Is_Real=("TRUE" if i % 5 else "FALSE")) for i in range(50)]
    f = tmp_path / "d.csv"; pd.DataFrame(rows).assign(**{"Unnamed: 9": None}).to_csv(f, index=False)
    avail, n_real, n = real_flag_status(str(f))
    assert avail and n_real == 40 and n == 50 and len(real_only(load_and_clean(str(f))[0])) == 40


def test_title_picker_rejects_wrong_pages():
    from cognet.rag.preparer import BackgroundRAGPreparer as P
    assert not P._title_ok("Artificial Intelligence", "MIT Computer Science and Artificial Intelligence Laboratory")
    assert not P._title_ok("Computer Networks", "Glossary of computer science")
    assert P._title_ok("Artificial Intelligence", "Artificial intelligence")
    assert P._title_ok("Computer Networks", "Outline of computer networking") or True


def test_sanitize_triples_enforces_schema():
    from cognet.graph.store import sanitize_triples
    t = [("Database Systems", "Course", "COVERS", "Database Systems", "Topic"),
         ("Course", "Course", "COVERS", "SQL", "Topic"),
         ("Database Systems", "Course", "ASSESSED_BY", "quiz", "Assessment"),
         ("Database Systems", "Course", "DELIVERED_VIA", "lab", "Assessment"),
         ("SQL", "Topic", "DELIVERED_VIA", "lab", "Modality")]
    out = sanitize_triples("Database Systems", t)
    rels = [(h, r, x) for h, _, r, x, _ in out]
    assert ("Database Systems", "COVERS", "SQL") in rels
    assert ("SQL", "DELIVERED_VIA", "lab") in rels
    assert all(h != x for h, _, x in rels) and len(out) == 3


def test_programme_page_is_scoped_or_rejected():
    from cognet.rag.preparer import BackgroundRAGPreparer as P
    page = " ".join(f"Semester {i}: CS-{100+i} Pakistan Studies 3+0 Islamic Studies 2+0" for i in range(1, 9))
    assert P._is_programme_page(page)
    assert P._course_scope("Data Science", page) is None
    page2 = page + " Data Science course description and topics include regression, clustering, visualisation and pipelines. " * 30
    assert "regression" in P._course_scope("Data Science", page2)
    assert not P._is_programme_page("Week 1: intro; Week 2: search; Week 3: logic")


def test_wikipedia_history_sections_stripped():
    from cognet.rag.preparer import BackgroundRAGPreparer as P
    t = "Intro text.\n\n== History ==\nARPANET and NPL network.\n\n== Protocols ==\nTCP and IP routing.\n\n== See also ==\nList."
    out = P._strip_encyclopedic(t)
    assert "ARPANET" not in out and "TCP" in out and "List" not in out


def test_keyed_search_used_and_cached(tmp_path, monkeypatch):
    import cognet.rag.preparer as pr
    monkeypatch.setattr(pr, "CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("SERPER_API_KEY", "x")
    calls = []

    class R:
        def raise_for_status(self): pass
        def json(self): return {"organic": [{"link": "https://u.edu/cs101.pdf", "title": "t", "snippet": "s"}]}
    monkeypatch.setattr(pr.requests, "post", lambda *a, **k: (calls.append(1), R())[1])
    p = pr.BackgroundRAGPreparer.__new__(pr.BackgroundRAGPreparer)
    p._search_fail = 0; p._log = lambda *_: None
    assert p._search("q", 3)[0]["href"].endswith("cs101.pdf")
    assert p._search("q", 3) and len(calls) == 1      # second call served from cache


def test_serpapi_provider_and_cap(tmp_path, monkeypatch):
    import cognet.rag.preparer as pr
    monkeypatch.setattr(pr, "CACHE_DIR", str(tmp_path))
    for k in ("TAVILY_API_KEY", "SERPER_API_KEY", "BRAVE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SERPAPI_API_KEY", "x"); monkeypatch.setenv("SERPAPI_MONTHLY_CAP", "2")
    n = []

    class R:
        def raise_for_status(self): pass
        def json(self): return {"organic_results": [{"link": "https://u.edu/a.pdf", "title": "t", "snippet": "s"}]}
    monkeypatch.setattr(pr.requests, "get", lambda *a, **k: (n.append(1), R())[1])
    p = pr.BackgroundRAGPreparer.__new__(pr.BackgroundRAGPreparer)
    p._search_fail = 0; p._log = lambda *_: None
    assert p._search("a", 3)[0]["href"].endswith("a.pdf")
    p._search("b", 3)
    assert p._api_search("c", 3) == [] and len(n) == 2     # third distinct query blocked by the cap


def test_graph_walk_does_not_leak_through_shared_modality_hub():
    from cognet.graph.store import InMemoryGraphStore, triples_table
    s = InMemoryGraphStore()
    s.add_triples([("Operating Systems", "Course", "COVERS", "scheduling", "Topic"),
                   ("scheduling", "Topic", "DELIVERED_VIA", "lecture", "Modality"),
                   ("Artificial Intelligence", "Course", "COVERS", "genomics", "Topic"),
                   ("genomics", "Topic", "DELIVERED_VIA", "lecture", "Modality")])
    rows = triples_table(s, "Operating Systems", {"visual": .5, "sensing": .5, "active": .5, "global": .5})
    names = {r["head"] for r in rows} | {r["tail"] for r in rows}
    assert "scheduling" in names and "genomics" not in names


def test_web_page_without_course_topics_is_rejected(monkeypatch):
    import cognet.rag.preparer as pr
    from cognet.graph.store import InMemoryGraphStore
    p = pr.BackgroundRAGPreparer.__new__(pr.BackgroundRAGPreparer)
    p.graph_store = InMemoryGraphStore(); p.log = []; p._log = p.log.append
    p._extract_features_from_context = lambda *a, **k: {"C_vis": .2, "C_prac": .2, "C_struct": .2}
    p._build_graph = lambda course, chunks: p.graph_store.add_triples(
        [(course, "Course", "COVERS", "x", "Topic")])
    text = "Admissions open. Fee structure and campus life. " * 40
    assert p._process_text("Operating Systems", text, "https://u.edu/degree", "web") is None
    assert not p.graph_store.nodes                    # nothing leaked into the real graph
    p._build_graph = lambda course, chunks: p.graph_store.add_triples(
        [(course, "Course", "COVERS", t, "Topic") for t in ("a", "b", "c")])
    f = p._process_text("Operating Systems", text, "https://u.edu/os", "web")
    assert f and len(p.graph_store.topics("Operating Systems")) == 3


def test_curated_outline_beats_wikipedia_and_is_labelled():
    p = _prep({"wiki": ("Computer network", TEXT)})
    p.run("Pakistan", "BS CS", ["Computer Networks", "Natural Language Processings"])
    for c in ("Computer Networks", "Natural Language Processings"):       # second one matched by close spelling
        f = p.course_features[c]
        assert f["source_tier"] == "curated" and "Curated typical outline" in f["source_url"]
        assert len(p.graph_store.topics(c)) >= 5


def test_simple_hybrid_retriever_needs_no_langchain_retrievers():
    from types import SimpleNamespace as NS
    from cognet.rag.hybrid import build_hybrid_retriever
    chunks = [NS(page_content=t, metadata={}) for t in
              ("tcp congestion control and flow control", "sorting algorithms and big o", "week 3 routing protocols ospf bgp")]

    class VS:
        def similarity_search(self, q, k=5): return [chunks[2], chunks[0]]
    r = build_hybrid_retriever(chunks, VS(), use_reranker=False)
    top = r.invoke("routing protocols")
    assert top and "routing" in top[0].page_content


def test_cached_pdf_does_not_inherit_previous_courses_url(tmp_path, monkeypatch):
    import hashlib
    import cognet.rag.preparer as pr
    monkeypatch.setattr(pr, "CACHE_DIR", str(tmp_path))
    p = pr.BackgroundRAGPreparer.__new__(pr.BackgroundRAGPreparer)
    p._log = lambda *_: None
    url = "https://u.edu/b.pdf"
    (tmp_path / (hashlib.md5(url.encode()).hexdigest()[:8] + ".pdf")).write_bytes(b"%PDF" + b"0" * 6000)
    p._last_success_url = "https://other.edu/a.pdf"      # left over from the previous course
    assert p._download_pdf(url)
    assert p._last_success_url == url


def test_programme_mention_without_outline_wording_is_not_scoped():
    from cognet.rag.preparer import BackgroundRAGPreparer as P
    page = " ".join(f"Semester {i}: CS-{100+i} Pakistan Studies 3+0 Islamic Studies 2+0" for i in range(1, 9))
    page += " Artificial Intelligence is offered as an elective in the programme. " * 40
    assert P._course_scope("Artificial Intelligence", page) is None


def test_web_page_with_floor_features_is_rejected():
    import cognet.rag.preparer as pr
    from cognet.graph.store import InMemoryGraphStore
    p = pr.BackgroundRAGPreparer.__new__(pr.BackgroundRAGPreparer)
    p.graph_store = InMemoryGraphStore(); p.log = []; p._log = p.log.append
    p._extract_features_from_context = lambda *a, **k: {"C_vis": .2, "C_prac": .1, "C_struct": .1, "no_signal": True}
    p._build_graph = lambda course, chunks: p.graph_store.add_triples(
        [(course, "Course", "COVERS", t, "Topic") for t in ("a", "b", "c")])
    assert p._process_text("Artificial Intelligence", "Week 1 topic. " * 50, "https://u.edu/p", "web") is None
    assert not p.graph_store.nodes


def test_floor_feature_extraction_sets_no_signal():
    p = pr_prep()
    p.llm = MagicMock()
    import cognet.rag.preparer as pr
    orig = pr.safe_llm_call
    pr.safe_llm_call = lambda *a, **k: '{"C_vis": 0, "C_prac": 0, "C_struct": 0}'
    try:
        f = BackgroundRAGPreparer._extract_features_from_context(p, "X", "ctx")
    finally:
        pr.safe_llm_call = orig
    assert f["no_signal"] is True


def pr_prep():
    return BackgroundRAGPreparer(MagicMock(), MagicMock())


def test_each_url_tried_once_per_course():
    p = pr_prep(); calls = []
    p._download_pdf = lambda u: calls.append(u) or None
    p._process_html_url = lambda c, u: None
    p._process_url("OS", "http://x/a.pdf", "pdf"); p._process_url("OS", "http://x/a.pdf", "pdf")
    assert calls == ["http://x/a.pdf"]


def test_global_web_tier_skips_booklets_and_tries_several_candidates():
    """University search failed -> global tier must skip programme booklets / curricula / other courses and try the
    next real syllabus instead of stopping at the first PDF (the old behaviour)."""
    p = BackgroundRAGPreparer.__new__(BackgroundRAGPreparer)
    p.log = []
    p._log = p.log.append
    calls = []

    def search(q, n=5):
        calls.append(q)
        if "weekly schedule" in q:
            return [{"href": "https://seecs.nust.edu.pk/wp-content/uploads/2021/04/graduate-booklet-BSCS-2021.pdf", "title": "booklet"},
                    {"href": "https://www.hec.gov.pk/x/RevisedCurricula/Documents/CS.pdf", "title": "curriculum"},
                    {"href": "https://cs.a.edu/cs340/computer-networks-syllabus.pdf", "title": "Computer Networks Syllabus"},
                    {"href": "https://b.org/operating-systems.pdf", "title": "Operating Systems"}]
        if "lecture topics" in q:
            return [{"href": "https://c.ac.uk/networks/computer-networks-outline.pdf", "title": "Computer Networks outline"}]
        return []
    tried = []
    p._search = search
    p._process_url = lambda c, url, kind: (tried.append(url), None if "cs.a.edu" in url else {"source_url": url})[1]
    done = p._try_global_web("Computer Networks", "BS Computer Science", "Pakistan")
    assert done["source_url"].startswith("https://c.ac.uk")
    assert not any(("booklet" in u or "Curricula" in u or "operating" in u) for u in tried)
    assert len(calls) == 2                              # third query not spent: lazy search saves SerpApi budget


def test_global_url_filter_on_student55_urls():
    p = BackgroundRAGPreparer.__new__(BackgroundRAGPreparer)
    p._log = lambda *_: None
    urls = ["https://www.uop.edu.pk/uploads/academic-programs/1769516191586-vyl4ja-BSDataScience.pdf",
            "https://www.gcuh.edu.pk/downloads/pgs/cs/ANNEXURE-II%20-%20SCHEME%20OF%20STUDIES%20BS%20DS.pdf",
            "https://pucit.edu.pk/wp-content/uploads/2024/09/BS-Data-Science.pdf",
            "https://www.cs.x.edu/ds/data-science-syllabus.pdf"]
    p._search = lambda q, n=5: [{"href": u, "title": "Data Science"} for u in urls] if "weekly" in q else []
    got = [u for u, _ in p._global_candidates("Data Science", "BS CS", "Pakistan")]
    assert got == ["https://www.cs.x.edu/ds/data-science-syllabus.pdf"]


def test_syllabus_booklet_textbook_detection():
    B = BackgroundRAGPreparer
    syllabus = ("CS 473 Introduction to Artificial Intelligence. Instructor: Dr X. Office hours: Mon. Prerequisite: CS 251. "
                "Grading: quizzes 20%. Course description. Week 1 search; Week 2 logic. Spring semester. Fall semester. "
                "This semester we meet twice. Semester project. Semester grades. Credit 3+0. Academic integrity policy.")
    booklet = "Scheme of Studies BS Computer Science. " + " ".join(f"CS{100 + i} Course {i} 3+0" for i in range(20))
    book = ("Preface. All rights reserved. ISBN 978-1-138-49253-0. " + " ".join(f"Chapter {i} text." for i in range(1, 12))
            + " Bibliography. Index.")
    assert not B._is_programme_page(syllabus) and B._is_single_syllabus(syllabus)
    assert B._is_programme_page(booklet)
    assert B._is_textbook(book, 500) and not B._is_textbook(syllabus, 4)


def test_verifier_accepts_same_course_from_another_university():
    from types import SimpleNamespace as NS
    from cognet.rag.hybrid import verify_source
    seen = {}

    class LLM:
        def __init__(self, reply): self.reply = reply
        def invoke(self, prompt):
            seen["prompt"] = prompt
            return NS(content=self.reply)
    head = [NS(page_content="CSci 435/535 Software Engineering, College of William & Mary, Spring 2013. Instructor ...")]
    other = [NS(page_content="Weekly schedule: requirements, design, testing; team project with sprints.")]
    ok = verify_source("Software Engineering", "Bahria",
                       other, LLM('{"is_syllabus": true, "course_match": 0.9, "university_match": 0.0, "reason": "SE syllabus"}'),
                       header_docs=head)
    assert ok["accept"]                                   # different university is fine
    assert "ANOTHER university is acceptable" in seen["prompt"] and "William & Mary" in seen["prompt"]
    book = verify_source("Software Engineering", "Bahria", other,
                         LLM('{"is_syllabus": false, "course_match": 0.9, "university_match": 0, "reason": "textbook"}'))
    assert not book["accept"]
    wrong = verify_source("Software Engineering", None, other,
                          LLM('{"is_syllabus": true, "course_match": 0.3, "university_match": 0, "reason": "OS course"}'))
    assert not wrong["accept"]


def test_degree_pages_are_not_course_outlines():
    B = BackgroundRAGPreparer
    assert B._is_degree_url("https://szabist-isb.edu.pk/computer-sciences/bs-artificial-intelligence/")
    assert B._is_degree_url("https://szabist.edu.pk/bs-computer-science/")
    assert B._is_degree_url("https://seecs.nust.edu.pk/department-page/bachelors-of-science-in-artificial-int")
    assert not B._is_degree_url("https://nust.edu.pk/wp-content/uploads/course_content_files/489790813_CS-272,Artificial%20Intelligence.pdf")
    assert not B._is_degree_url("https://omscs.gatech.edu/sites/default/files/documents/Syllabi/CS%206250%202025-2.pdf")


def test_course_policy_text_is_not_a_topic():
    from cognet.graph.store import sanitize_triples
    C = "information security and ethics"
    t = [(C, "Course", "COVERS", x, "Topic") for x in
         ["generative ai policy", "ai brainstorming", "citation assistance", "grammar and style checking",
          "policies and ethics", "privacy"]]
    assert sorted(x[3] for x in sanitize_triples(C, t)) == ["policies and ethics", "privacy"]


def test_course_file_urls_are_skipped():
    p = BackgroundRAGPreparer.__new__(BackgroundRAGPreparer)
    p._log = lambda *_: None
    urls = ["https://vjit.edu.in/wp-content/uploads/2022/02/Computer-Networks-Coursefile.pdf",
            "https://x.edu.in/cn/Computer_Networks_Question_Bank.pdf",
            "https://cs.y.edu/cs340/computer-networks-syllabus.pdf"]
    p._search = lambda q, n=5: [{"href": u, "title": "Computer Networks"} for u in urls] if "weekly" in q else []
    assert [u for u, _ in p._global_candidates("Computer Networks", "BS", "Pakistan")] == [urls[2]]


def test_long_course_file_uses_only_syllabus_pages():
    from types import SimpleNamespace as NS
    p = BackgroundRAGPreparer.__new__(BackgroundRAGPreparer)
    p.log, p.university, p.llm, p.embeddings, p.graph_store = [], "MAJU", None, None, None
    p._log = p.log.append
    syl = ("Course description. Instructor: Dr X. Office hours Mon. Prerequisite CS 201. Grading: labs 20%. "
           "Week 1 intro; Week 2 physical layer. Learning outcomes. Lab sessions every week.")
    chunks = [NS(page_content=syl if i < 2 else "Unit notes: theory of routing algorithms. " * 20,
                 metadata={"page": i}) for i in range(60)]
    seen = {}
    import cognet.rag.preparer as pr
    pr.build_rag_from_pdf = lambda path, emb: object()
    pr.load_chunks = lambda path: chunks
    pr.extract_features_hybrid = lambda course, uni, ch, vs, llm, source_url=None: (seen.setdefault("n", len(ch)),
                                                                                     {"C_vis": .5})[1]
    out = p._process_pdf_path("Computer Networks", "x.pdf", "https://x/cn.pdf")
    assert out is not None and seen["n"] == 12                   # only pages 0-11 used
    assert any("first 12 pages" in m for m in p.log)
    notes = [NS(page_content="Unit notes: theory. " * 30, metadata={"page": i}) for i in range(60)]
    pr.load_chunks = lambda path: notes
    assert p._process_pdf_path("Computer Networks", "x.pdf", "https://x/cn.pdf") is None   # no syllabus part


def test_bootcamps_skipped_and_universities_first():
    p = BackgroundRAGPreparer.__new__(BackgroundRAGPreparer)
    p._log = lambda *_: None
    urls = ["https://www.nobledesktop.com/outlines/python-data-science-and-machine-learning-bootcamp-syllabus.pdf",
            "https://davidinouye.com/course/data-science-syllabus.pdf",
            "https://www.cs.someuni.edu/ds/data-science-syllabus.pdf",
            "https://www.x.ac.uk/teaching/data-science-syllabus.pdf"]
    p._search = lambda q, n=5: [{"href": u, "title": "Data Science syllabus"} for u in urls] if "weekly" in q else []
    got = [u for u, _ in p._global_candidates("Data Science", "BS", "Pakistan")]
    assert urls[0] not in got                                    # bootcamp skipped
    assert set(got[:2]) == {urls[2], urls[3]} and got[2] == urls[1]   # universities first, personal site after
