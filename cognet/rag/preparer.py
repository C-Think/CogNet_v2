"""Background RAG preparer: finds syllabi, retrieves evidence, extracts course features (SECTION 5)."""
import hashlib
import json
import os
import re
import time
import requests
from ddgs import DDGS
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dataclasses import dataclass
from typing import Dict, List, Optional
from cognet.config import BASE_DIR, CACHE_DIR, ENABLE_GRAPH, GRAPH_MAX_CHUNKS
from cognet.graph.store import InMemoryGraphStore, extract_triples, graph_features, enrich_course_graph, rule_based_topic_triples, sanitize_triples
from cognet.rag.hybrid import extract_features_hybrid
from cognet.rag.ingest import build_rag_from_pdf, load_chunks
from cognet.utils import safe_llm_call


LIB_DIR = os.path.join(BASE_DIR, "data", "syllabi")       # drop <course name>.txt / .md / .pdf here: used before any web search
UA = {"User-Agent": "Mozilla/5.0 (CogNet Advisor research tool)"}


@dataclass
class _Chunk:
    page_content: str


def _split(text: str, size: int = 900, overlap: int = 100) -> List[_Chunk]:
    text = re.sub(r"[ \t]+", " ", text or "").strip()
    out, i = [], 0
    while i < len(text):
        out.append(_Chunk(text[i:i + size]))
        i += size - overlap
    return out


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# SECTION 5: RAG PREPARER
class BackgroundRAGPreparer:
    def __init__(self, llm, embeddings):
        self.llm = llm
        self.embeddings = embeddings
        self.is_ready = False
        self.course_features = {}
        self.error = None
        self._last_success_url = None
        self.log: List[str] = []
        self.university = None
        self.graph_store = InMemoryGraphStore() if ENABLE_GRAPH else None

    def _log(self, msg):
        self.log.append(msg)
        print(f"[RAG] {msg}")

    def _build_graph(self, course, chunks):
        """Extract (Course)-COVERS->(Topic)-DELIVERED_VIA->(Modality) ... triples into the graph store."""
        if self.graph_store is None:
            return
        try:
            keys = ("week", "topic", "outline", "lab", "project", "unit", "chapter", "prerequisite")
            if len(chunks) > 2 * GRAPH_MAX_CHUNKS:
                # long document (syllabus book, prospectus): use the chunks that are about THIS course, not page 1..10
                words = [w for w in re.findall(r"[a-z]+", course.lower()) if len(w) > 2]
                def _score(c):
                    t = c.page_content.lower()
                    return 3 * sum(w in t for w in words) + sum(k in t for k in keys)
                chunks = sorted(chunks, key=_score, reverse=True)[:2 * GRAPH_MAX_CHUNKS]
            texts = [c.page_content for c in chunks if any(k in c.page_content.lower() for k in keys)]
            texts = (texts or [c.page_content for c in chunks])[:GRAPH_MAX_CHUNKS]
            triples = []
            for h, ht, r, tl, tt in extract_triples(course, texts, self.llm):
                if str(ht).lower() == "course":
                    h = course                      # anchor to the course the user typed
                triples.append((h, ht, r, tl, tt))
            triples += rule_based_topic_triples(course, [c.page_content for c in chunks])
            triples = sanitize_triples(course, triples)
            self.graph_store.add_triples(triples, source=course)
            added = enrich_course_graph(self.graph_store, course, [c.page_content for c in chunks])
            self._log(f"{course}: graph built ({len(triples)} LLM triples + {added} keyword-evidence triples)")
        except Exception as e:
            self._log(f"{course}: graph build failed ({type(e).__name__}: {e})")

    def _validate_pdf(self, content: bytes) -> bool:
        return content.startswith(b'%PDF') and len(content) >= 5120

    def _clean_url(self, url):
        import urllib.parse
        try:
            p = urllib.parse.urlparse(url)
            path = urllib.parse.unquote(p.path)
            encoded = urllib.parse.quote(path, safe="/,&+()'")
            return urllib.parse.urlunparse((p.scheme, p.netloc, encoded, p.params,
                                             p.query, p.fragment))
        except Exception:
            return url

    def _try_download_variants(self, base_url, timeout=15):
        import urllib.parse
        variants = [
            base_url, base_url.replace('+', '%20'), base_url.replace('+', '_'),
            base_url.replace('%20', '+'), base_url.replace(' ', '%20'),
            base_url.replace(' ', '+'), base_url.replace('%20', '_'),
            base_url.replace(' ', '+').replace('+', ''), base_url.replace('%20', '')
        ]
        try:
            dec = urllib.parse.unquote(base_url)
            pd = urllib.parse.urlparse(dec)
            variants.append(urllib.parse.urlunparse((pd.scheme, pd.netloc,
                                                      pd.path.replace(' ', '%20'),
                                                      pd.params, pd.query, pd.fragment)))
            variants.append(urllib.parse.urlunparse((pd.scheme, pd.netloc,
                                                      pd.path.replace('&', '%26'),
                                                      pd.params, pd.query, pd.fragment)))
        except Exception:
            pass
        variants = list(dict.fromkeys(variants))
        for u in variants:
            try:
                r = requests.get(u, timeout=timeout, verify=False, headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                    'Accept': 'application/pdf,text/html,*/*;q=0.9'
                })
                ct = r.headers.get('Content-Type', '').lower()
                if r.status_code == 200:
                    if 'text/html' in ct or 'text/plain' in ct:
                        continue
                    content = r.content
                    if (content.startswith(b'<!DOCTYPE') or content.startswith(b'<html')
                            or b'<head' in content[:200]):
                        continue
                    if self._validate_pdf(content):
                        fname = hashlib.md5(u.encode()).hexdigest()[:8] + '.pdf'
                        return (content, fname, u)
            except Exception:
                continue
        return None

    def _download_pdf(self, url, timeout=15):
        cleaned = self._clean_url(url)
        self._last_success_url = None                  # never carry a previous course's URL over (it mislabelled sources)
        path = os.path.join(CACHE_DIR, hashlib.md5(url.encode()).hexdigest()[:8] + '.pdf')
        if os.path.exists(path) and os.path.getsize(path) > 5120:
            with open(path, 'rb') as f:
                if f.read(4) == b'%PDF':
                    self._last_success_url = url
                    return path
            try:
                os.remove(path)
            except Exception:
                pass
        result = (self._try_download_variants(cleaned, timeout)
                  or self._try_download_variants(url, timeout))
        if result:
            content, fname, success_url = result
            path = os.path.join(CACHE_DIR, fname)
            with open(path, 'wb') as f:
                f.write(content)
            self._last_success_url = success_url
            return path
        return None

    def _scrape_course_page(self, url, timeout=15):
        from bs4 import BeautifulSoup
        try:
            r = requests.get(url, timeout=timeout, verify=False, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            if r.status_code == 200:
                soup = BeautifulSoup(r.text, 'html.parser')
                for el in soup(['script', 'style', 'meta', 'link', 'noscript']):
                    el.decompose()
                text = ' '.join(soup.get_text(separator=' ').split())
                if len(text) > 50 and any(kw in text.lower() for kw in
                                          ['syllabus', 'credit', 'outline', 'topic',
                                           'course', 'week', 'module']):
                    return text
        except Exception:
            pass
        return None

    # ---------- web search with fast failure (cloud hosts often get blocked / time out) ----------
    _search_fail = 0

    @staticmethod
    def _secret(name):
        v = os.environ.get(name)
        if v:
            return v
        try:
            import streamlit as st
            return st.secrets[name] if name in st.secrets else None
        except Exception:
            return None

    def _api_search(self, query, n):
        """Keyed search APIs (work from cloud hosts, unlike scraped DuckDuckGo). Order: Tavily, Serper, Brave."""
        key = self._secret("TAVILY_API_KEY")
        if key:
            r = requests.post("https://api.tavily.com/search", timeout=12,
                              json={"api_key": key, "query": query, "max_results": n, "search_depth": "basic"})
            r.raise_for_status()
            return [{"href": x.get("url", ""), "title": x.get("title", ""), "body": x.get("content", "")}
                    for x in r.json().get("results", [])]
        key = self._secret("SERPER_API_KEY")
        if key:
            r = requests.post("https://google.serper.dev/search", timeout=12, headers={"X-API-KEY": key},
                              json={"q": query, "num": n})
            r.raise_for_status()
            return [{"href": x.get("link", ""), "title": x.get("title", ""), "body": x.get("snippet", "")}
                    for x in r.json().get("organic", [])]
        key = self._secret("BRAVE_API_KEY")
        if key:
            r = requests.get("https://api.search.brave.com/res/v1/web/search", timeout=12,
                             headers={"X-Subscription-Token": key, "Accept": "application/json"},
                             params={"q": query, "count": n})
            r.raise_for_status()
            return [{"href": x.get("url", ""), "title": x.get("title", ""), "body": x.get("description", "")}
                    for x in (r.json().get("web") or {}).get("results", [])]
        key = self._secret("SERPAPI_API_KEY")
        if key:
            cap = int(self._secret("SERPAPI_MONTHLY_CAP") or 150)
            cf = os.path.join(CACHE_DIR, "serpapi_count_" + time.strftime("%Y%m") + ".txt")
            try:
                used = int(open(cf).read().strip())
            except Exception:
                used = 0
            if used >= cap:
                self._log(f"SerpApi cap of {cap} searches this month reached; not calling it")
                return []
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(cf, "w") as fh:
                fh.write(str(used + 1))
            params = {"engine": "google", "q": query, "num": n, "api_key": key}
            try:
                r = requests.get("https://serpapi.com/search.json", timeout=25, params=params)
            except requests.exceptions.Timeout:           # Student_66: one ReadTimeout lost a whole course
                self._log("SerpApi timeout; retrying once")
                r = requests.get("https://serpapi.com/search.json", timeout=35, params=params)
            r.raise_for_status()
            return [{"href": x.get("link", ""), "title": x.get("title", ""), "body": x.get("snippet", "")}
                    for x in r.json().get("organic_results", [])]
        return None

    def _search(self, query: str, n: int = 5):
        """Cached search: keyed API when configured, otherwise DuckDuckGo (often blocked on shared cloud hosts)."""
        ck = os.path.join(CACHE_DIR, "search_" + hashlib.md5(f"{n}|{query}".encode()).hexdigest() + ".json")
        try:
            with open(ck, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            pass
        try:
            res = self._api_search(query, n)
            if res is not None:
                if res:
                    os.makedirs(CACHE_DIR, exist_ok=True)
                    with open(ck, "w", encoding="utf-8") as fh:
                        json.dump(res, fh)
                return res
        except Exception as e:
            self._log(f"search API error ({type(e).__name__}); falling back to DuckDuckGo")
        if self._search_fail >= 2:
            return []
        last = None
        for backend in ("auto", "duckduckgo", "bing", "brave"):
            try:
                with DDGS(timeout=8) as d:
                    try:
                        res = list(d.text(query, max_results=n, backend=backend))
                    except TypeError:                       # older ddgs without backend=
                        res = list(d.text(query, max_results=n))
                res = [x for x in res if str(x.get("href") or "").startswith(("http://", "https://"))]
                if res:            # Student_66: the bing backend returned relative '/go/v1/...' redirect links
                    self._search_fail = 0
                    return res
            except Exception as e:
                last = e
        if last is not None:
            self._search_fail += 1
            if self._search_fail >= 2:
                self._log(f"web search unavailable from this host ({type(last).__name__}); "
                          f"add TAVILY_API_KEY or SERPER_API_KEY in Streamlit secrets, or use library/reference sources")
        return []

    def _search_university_domain(self, course, degree, university, country):
        try:
            uni_parts = [p.lower() for p in university.split() if len(p) > 3]
            base = university.lower().replace(' ', '').replace('&', '').replace('.', '')
            domains = [f"{base}.edu.pk", f"{base}.pk", f"{base}.edu"]
            words = university.split()
            if len(words) >= 2:
                acr = ''.join([w[0].lower() for w in words if w[0].isalpha()])
                domains += [f"{acr}.edu.pk", f"{acr}.pk", f"{acr}.edu"]
            queries = [f"{course} {university} {degree} syllabus",
                       f"{course} {university} course outline",
                       f"{course} {university} syllabus filetype:pdf",
                       f"{course} syllabus site:{domains[0]}"]
            for q in queries:
                for r in self._search(q, 5):
                    url = (r.get('href') or '').strip()
                    ul = url.lower()
                    if not url or not (any(d and d in ul for d in domains) or any(p in ul for p in uni_parts)):
                        continue
                    cd = ".pk" if country.lower() == "pakistan" else ".edu" if country.lower() == "usa" else ""
                    if cd and cd not in ul:
                        continue
                    if self._is_degree_url(url) or any(b in ul for b in self._NOT_A_SYLLABUS):
                        self._log(f"{course}: skipping {url[:70]} (degree/programme page, not a course outline)")
                        continue
                    return (url, 'pdf' if '.pdf' in ul else 'html')
        except Exception:
            pass
        return None

    @staticmethod
    def _is_degree_url(url: str) -> bool:
        """URL of a DEGREE page (e.g. .../computer-sciences/bs-artificial-intelligence/), not a course outline.
        Student_60: SZABIST's BS-AI programme page was accepted as the 'Artificial Intelligence' syllabus."""
        from urllib.parse import unquote, urlparse
        path = unquote(urlparse(url).path.lower()).strip("/")
        segs = [re.sub(r"[\s_]+", "-", x) for x in path.split("/") if x]
        if not segs:
            return True                                        # bare home page
        last = re.sub(r"\.(html?|php|aspx?|pdf)$", "", segs[-1])
        degree = re.match(r"(bs|ms|be|bsc|msc|mphil|phd|bachelors?|masters?|associate|adp)-", last) or \
            last in ("bs", "ms", "phd", "undergraduate", "postgraduate", "programs", "programmes")
        prog = any(x in ("programs", "programmes", "academic-programs", "degree-programs", "admissions", "departments")
                   for x in segs)
        return bool(degree or prog)

    def _search_course_outline(self, course, degree, country, university=None):
        qs = []
        if university:
            qs.append(f"{course} {university} {degree} syllabus filetype:pdf")
        qs += [f"{course} {degree} syllabus {country} filetype:pdf", f"{course} course outline filetype:pdf",
               f"{course} syllabus filetype:pdf"]
        for q in qs:
            for r in self._search(q, 5):
                url = (r.get('href') or '').strip()
                if url and '.pdf' in url.lower():
                    return url
        return None

    # ---------- global web tier (any institution worldwide) ----------
    _NOT_A_SYLLABUS = ("booklet", "prospectus", "brochure", "handbook", "catalog", "catalogue", "scheme-of-stud",
                       "scheme_of_stud", "schemeofstud", "admission", "fee", "merit", "calendar", "roadmap", "study-plan",
                       "studyplan", "curriculum-20", "revisedcurricula", "/curricula/")
    # Commercial training providers and document-sharing sites: their "syllabi" are bootcamps or uploaded copies,
    # not university courses (Student_63: a Noble Desktop data-science bootcamp became the Data Science syllabus).
    _NON_ACADEMIC = ("bootcamp", "nobledesktop", "udemy.", "coursera.", "simplilearn", "edureka", "geeksforgeeks",
                     "javatpoint", "tutorialspoint", "datacamp", "codecademy", "upgrad", "greatlearning",
                     "intellipaat", "w3schools", "scribd.", "slideshare.", "studocu.", "coursehero.", "academia.edu",
                     "researchgate.", "amazon.", "pdfcoffee", "dokumen.pub", "vdoc.pub")

    @staticmethod
    def _is_academic_host(url: str) -> bool:
        """University / college host: *.edu, *.edu.xx, *.ac.xx, or a host naming a university, college or institute."""
        from urllib.parse import urlparse
        host = urlparse(url).netloc.lower().split(":")[0]
        return bool(re.search(r"(\.edu|\.edu\.[a-z]{2}|\.ac\.[a-z]{2})$", host)
                    or re.search(r"univ|college|institut|\buni-|polytechnic|school", host))

    GLOBAL_MAX_TRIES = 4                  # candidate pages/PDFs actually downloaded per course
    LONG_DOC_PAGES = 30                   # PDFs this long are course files / lecture notes, not syllabi
    SYLLABUS_PAGES = 12                   # ... of which only the opening pages (the syllabus part) are used
    GLOBAL_MAX_QUERIES = 3                # search calls per course in this tier (SerpApi budget)

    def _global_candidates(self, course, degree, country):
        """Yield (url, type) candidates for this course's syllabus from ANY institution, best first, lazily, so a
        search call is only spent when the previous query's candidates are exhausted. Programme booklets,
        prospectuses and catalogues are skipped by URL, because they list many courses and were the main reason
        the old single-result search failed (it returned the first PDF, usually the programme booklet)."""
        toks = [w for w in re.findall(r"[a-z]+", course.lower()) if len(w) > 2 and w not in ("and", "the", "for")]
        queries = [f"{course} course syllabus weekly schedule filetype:pdf",
                   f"{course} course outline lecture topics {country} filetype:pdf",
                   f"{course} course syllabus lectures labs assignments site:edu"][:self.GLOBAL_MAX_QUERIES]
        seen = set()
        self._gstats = {"results": 0, "other_course": 0, "booklet_or_programme": 0, "non_academic": 0}
        for q in queries:
            scored = []
            for r in self._search(q, 10):
                self._gstats["results"] += 1
                url = (r.get("href") or "").strip()
                ul = url.lower()
                from urllib.parse import unquote
                norm = re.sub(r"[\s_\-%]+", " ", unquote(ul))
                fname = norm.rsplit("/", 1)[-1]
                if (not url or url in seen or any(b in ul for b in self._NOT_A_SYLLABUS)
                        or any(b in norm for b in ("scheme of stud", "academic program", "/programs/", "programme",
                                                   "annexure", "/books/", "textbook", "lecture notes",
                                                   "coursefile", "course file", "question bank", "lab manual"))
                        or re.match(r"(bs|ms|be|bsc|msc|bachelor|master|phd)s? ", fname)):
                    if url and url not in seen:
                        self._gstats["booklet_or_programme"] += 1
                    continue
                seen.add(url)
                text = (ul + " " + str(r.get("title", "")).lower())
                hit = sum(t in text for t in toks) / max(1, len(toks))      # course words in URL or title
                if hit < 0.5:
                    self._gstats["other_course"] += 1
                    continue                                                 # page is probably about another course
                if any(m in ul for m in self._NON_ACADEMIC):
                    self._gstats["non_academic"] += 1
                    continue                                                 # bootcamp / training company / doc-share
                # university hosts are tried first; other hosts (e.g. a lecturer's own site) only after them
                scored.append((hit + (0.1 if ".pdf" in ul else 0.0) + (1.0 if self._is_academic_host(url) else 0.0),
                               url))
            for _, url in sorted(scored, reverse=True):
                yield url, ("pdf" if ".pdf" in url.lower().split("?")[0] else "html")

    def _try_global_web(self, course, degree, country):
        tries = 0
        for url, kind in self._global_candidates(course, degree, country):
            if tries >= self.GLOBAL_MAX_TRIES:
                break
            tries += 1
            self._log(f"{course}: global search candidate {tries} -> {kind} {url[:80]}")
            done = self._process_url(course, url, kind)
            if done:
                return done
        if tries == 0:
            g = getattr(self, "_gstats", {}) or {}
            self._log(f"{course}: global search found no course-specific syllabus page "
                      f"({g.get('results', 0)} results: {g.get('other_course', 0)} about another course, "
                      f"{g.get('booklet_or_programme', 0)} booklets/programme pages, "
                      f"{g.get('non_academic', 0)} non-academic)")
        return None

    # ---------- non-web sources ----------
    def _library_source(self, course):
        """data/syllabi/<course>.(txt|md|pdf): a local syllabus. Exact name first, then a close spelling."""
        import difflib
        names = {}
        if os.path.isdir(LIB_DIR):
            for fn in os.listdir(LIB_DIR):
                stem, ext = os.path.splitext(fn)
                if ext.lower() in (".pdf", ".txt", ".md") and stem.lower() != "readme":
                    names.setdefault(stem, []).append(fn)
        want = _slug(course)
        if want not in names:
            close = difflib.get_close_matches(want, list(names), n=1, cutoff=0.86)
            want = close[0] if close else None
        if not want:
            return None
        for ext in (".pdf", ".txt", ".md"):
            if want + ext in names[want]:
                return os.path.join(LIB_DIR, want + ext)
        return None

    @staticmethod
    def _is_curated(path):
        try:
            with open(path, encoding="utf-8", errors="ignore") as fh:
                return fh.readline().startswith("# CURATED")
        except Exception:
            return False

    def _process_library(self, c, lib, tier):
        if lib.endswith(".pdf"):
            done = self._process_pdf_path(c, lib, f"Library: {os.path.basename(lib)}")
        else:
            with open(lib, encoding="utf-8", errors="ignore") as fh:
                label = ("Curated typical outline: " if tier == "curated" else "Library: ") + os.path.basename(lib)
                done = self._process_text(c, fh.read(), label, tier)
        if done:
            done["source_tier"] = tier
        return done

    _BAD_TITLE = re.compile(r"laborator|institute|university|glossary|list of|index of|timeline|"
                            r"conference|journal|society|association|company|\(disambiguation\)", re.I)

    @staticmethod
    def _title_ok(course, title):
        """Accept a page only if its title is the course itself (or 'Outline of ...'), never a lab/list/org page."""
        if BackgroundRAGPreparer._BAD_TITLE.search(title):
            return False
        def norm(x):
            return re.sub(r"[^a-z0-9 ]", "", x.lower()).replace("outline of ", "").strip()
        c, t = norm(course), norm(title)
        words = [w for w in c.split() if len(w) > 2]
        return bool(c) and (c == t or c in t or t in c or (words and all(w in t for w in words)))

    @staticmethod
    def _strip_encyclopedic(text):
        """Drop history / references / see-also sections: they are not course topics."""
        bad = re.compile(r"^==+\s*(history|etymology|see also|references|further reading|external links|notes|"
                         r"timeline|society|criticism|controversy)\b.*?==+\s*$", re.I | re.M)
        parts, keep, skipping = re.split(r"(?m)^(==+[^=\n]+==+)\s*$", text), [], False
        keep.append(parts[0])
        for i in range(1, len(parts) - 1, 2):
            head, body = parts[i], parts[i + 1]
            skipping = bool(bad.match(head))
            if not skipping:
                keep.append(head + "\n" + body)
        return "\n".join(keep)

    def _wikipedia_text(self, course):
        try:
            cands = [course, f"Outline of {course}", f"{course} (computer science)"]
            r = requests.get("https://en.wikipedia.org/w/api.php", headers=UA, timeout=10, params={
                "action": "opensearch", "format": "json", "search": course, "limit": 5})
            cands += list(r.json()[1])
            for title in cands:
                if not self._title_ok(course, title):
                    continue
                q = requests.get("https://en.wikipedia.org/w/api.php", headers=UA, timeout=10, params={
                    "action": "query", "format": "json", "titles": title, "redirects": 1,
                    "prop": "extracts", "explaintext": 1, "exlimit": 1})
                pg = next(iter((q.json().get("query") or {}).get("pages", {}).values()), None)
                txt = self._strip_encyclopedic(pg.get("extract", "")) if pg else ""
                if pg and self._title_ok(course, pg.get("title", "")) and len(txt) > 800:
                    return pg["title"], txt[:9000]
        except Exception as e:
            self._log(f"{course}: reference lookup failed ({type(e).__name__})")
        return None

    def _llm_outline(self, course):
        try:
            p = ChatPromptTemplate.from_messages([
                SystemMessage(content="Draft a typical 12-week university course outline as plain text. "
                                      "Format: 'Week N: topic one; topic two; topic three' (one line per week), then a line "
                                      "'Lab sessions: ...', a line 'Assessments: quiz, assignment, midterm, project, final exam' "
                                      "(only those that usually apply) and 'Prerequisites: ...'."),
                HumanMessage(content=f"Course: {course}")])
            t = safe_llm_call(p | self.llm | StrOutputParser(), {})
            return t if t and len(t) > 200 else None
        except Exception:
            return None

    def _process_text(self, course, text, source_label, tier):
        """Any text source -> features + course graph. Used for uploads, library files, scraped pages, references."""
        chunks = _split(text)
        if not chunks:
            return None
        keys = ("week", "topic", "outline", "lab", "project", "objective", "credit", "unit", "chapter", "assess")
        rel = [c.page_content for c in chunks if any(k in c.page_content.lower() for k in keys)] or [c.page_content for c in chunks]
        if tier == "web" and self.graph_store is not None:
            # quality gate: build in a scratch graph first; a web page with <3 course topics is not a syllabus
            real, scratch = self.graph_store, InMemoryGraphStore()
            self.graph_store = scratch
            try:
                self._build_graph(course, chunks)
            finally:
                self.graph_store = real
            n_top = len(scratch.topics(course))
            f0 = self._extract_features_from_context(course, "\n".join(rel)[:2000])
            if f0.get("no_signal"):
                self._log(f"{course}: web page gave no usable teaching-style evidence -> trying next source")
                return None
            if n_top < 3:
                self._log(f"{course}: web page gave only {n_top} course topics -> not a usable syllabus, trying next source")
                return None
            real.add_triples([(h, scratch.nodes.get(h, ""), r, t, scratch.nodes.get(t, ""))
                              for h, lst in scratch.out.items() for r, t in lst], source=course)
            graph_done = True
        else:
            graph_done = False
        f = f0 if graph_done else self._extract_features_from_context(course, "\n".join(rel)[:2000])
        f["source_url"], f["source_tier"] = source_label, tier
        if not graph_done:
            self._build_graph(course, chunks)
        if self.graph_store is not None:
            f["graph_features"] = graph_features(self.graph_store, course)
        self._log(f"{course}: features + graph from {tier} source")
        return f

    def _process_provided(self, course, prov):
        if prov.get("pdf_bytes"):
            path = os.path.join(CACHE_DIR, f"provided_{hashlib.md5(prov['pdf_bytes']).hexdigest()}.pdf")
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(prov["pdf_bytes"])
            f = self._process_pdf_path(course, path, "Uploaded syllabus (PDF)")
            if f:
                f["source_tier"] = "provided"
                return f
        if (prov.get("text") or "").strip():
            return self._process_text(course, prov["text"], "Uploaded syllabus (text)", "provided")
        if (prov.get("url") or "").strip():
            f = self._process_url(course, prov["url"].strip(), 'pdf' if prov["url"].lower().endswith('.pdf') else 'html')
            if f:
                f["source_tier"] = "provided"
            return f
        return None

    def _extract_features_from_context(self, course, context):
        try:
            prompt = ChatPromptTemplate.from_messages([
                SystemMessage(content="Rate this course on Visual, Practical, Structured (0-1). Output strict JSON: C_vis, C_prac, C_struct."),
                HumanMessage(content=f"Course: {course}\nContext: {context[:2000]}")
            ])
            res = safe_llm_call(prompt | self.llm | StrOutputParser(), {})
            match = re.search(r'\{.*\}', res, re.DOTALL)
            f = json.loads(match.group()) if match else {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.5}
            f["C_vis"] = max(0.2, min(1.0, f.get("C_vis", 0.5)))
            f["C_prac"] = max(0.1, min(1.0, f.get("C_prac", 0.5)))
            f["C_struct"] = max(0.1, min(1.0, f.get("C_struct", 0.5)))
            f["no_signal"] = bool(f["C_vis"] <= 0.2 and f["C_prac"] <= 0.1 and f["C_struct"] <= 0.1)
            if f["C_vis"] >= 0.95 and f["C_prac"] >= 0.95 and f["C_struct"] >= 0.95:
                f["C_vis"], f["C_prac"], f["C_struct"] = 0.9, 0.8, 0.8

            cp = ChatPromptTemplate.from_messages([
                SystemMessage(content="Extract ONLY credit hours from context. Output only the pattern like '3+1'. If not found, output 'Unknown'."),
                HumanMessage(content=f"Context: {context[:1500]}")
            ])
            raw = safe_llm_call(cp | self.llm | StrOutputParser(), {}).strip()
            ch = "Unknown"
            for pat in [r'(\d+)\s*\+\s*(\d+)', r'Credit Hours?\s*:\s*(\d+)',
                        r'(\d+)\s*credits', r'(\d+)\s*Cr\.\s*Hrs\.', r'(\d+)\s*CH']:
                m = re.search(pat, raw, re.IGNORECASE)
                if m:
                    ch = f"{m.group(1)}+{m.group(2)}" if '+' in pat else f"{m.group(1)}+0"
                    break
            if ch == "Unknown":
                lab_kw = ["lab", "practical", "programming", "graphics", "networks",
                          "compiler", "database", "web", "software", "game", "hci",
                          "human computer", "interaction"]
                ch = "3+1" if any(k in course.lower() for k in lab_kw) else "3+0"
            f["credit_hours"] = ch
            return f
        except Exception:
            return {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.5, "credit_hours": "3+0"}

    def _apply_semantic_fallback(self, course):
        try:
            p = ChatPromptTemplate.from_messages([
                SystemMessage(content="Estimate Visual, Practical, Structured scores for this CS course. Output JSON: C_vis, C_prac, C_struct."),
                HumanMessage(content=f"Course: {course}")
            ])
            res = safe_llm_call(p | self.llm | StrOutputParser(), {})
            m = re.search(r'\{.*\}', res, re.DOTALL)
            f = json.loads(m.group()) if m else {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.5}
            f["C_vis"] = max(0.2, min(1.0, f.get("C_vis", 0.5)))
            f["C_prac"] = max(0.1, min(1.0, f.get("C_prac", 0.5)))
            f["C_struct"] = max(0.1, min(1.0, f.get("C_struct", 0.5)))
            lab_kw = ["lab", "practical", "programming", "graphics", "networks",
                      "compiler", "database", "web", "software", "game", "hci",
                      "human computer", "interaction"]
            f["credit_hours"] = "3+1" if any(k in course.lower() for k in lab_kw) else "3+0"
            return f
        except Exception:
            return {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.5, "credit_hours": "3+0"}

    def _ensure_distinct_features(self, fd):
        if len(fd) <= 1:
            return fd
        first = next(iter(fd.values()))
        if not all(abs(fd[c]["C_vis"] - first["C_vis"]) < 1e-9 and
                   abs(fd[c]["C_prac"] - first["C_prac"]) < 1e-9 and
                   abs(fd[c]["C_struct"] - first["C_struct"]) < 1e-9 for c in fd):
            return fd
        for c in fd:
            new = self._apply_semantic_fallback(c)
            old = fd[c]
            new["source_url"] = old.get("source_url", "Semantic estimation (no content found)")
            new["credit_hours"] = old.get("credit_hours", new["credit_hours"])
            for k in ("source_tier", "graph_features", "no_signal", "scoped"):      # keep the evidence trail; only the LLM scores were identical
                if k in old:
                    new[k] = old[k]
            fd[c] = new
        return fd

    @staticmethod
    def _is_single_syllabus(text):
        """Signals of ONE course's syllabus (instructor, office hours, grading, weekly schedule...)."""
        t = text.lower()
        sig = ("instructor", "office hours", "grading", "course objectives", "learning outcomes", "prerequisite",
               "textbook", "week 1", "week 2", "attendance", "academic integrity", "course description")
        return sum(k in t for k in sig) >= 4

    @classmethod
    def _is_programme_page(cls, text):
        """A degree-scheme page lists MANY DIFFERENT courses. Counting the word 'semester' or '3+0' patterns also
        flagged ordinary syllabi (Student_55: Purdue AI and TAMUT Networks syllabi were cut to a fragment), so this
        counts DISTINCT course codes and explicit programme phrases, and lets clear single-syllabus pages through."""
        t = text.lower()
        codes = {re.sub(r"[- ]", "", c) for c in re.findall(r"\b[a-z]{2,4}[- ]?\d{3}\b", t)}
        phrases = ("scheme of studies", "scheme of study", "semester-wise", "semester wise", "road map",
                   "roadmap", "programme structure", "program structure", "degree requirements", "study plan")
        n_phr = sum(p in t for p in phrases)
        if cls._is_single_syllabus(text) and len(codes) < 15 and n_phr == 0:
            return False
        return len(codes) >= 12 or n_phr >= 1 or (t.count("semester") >= 8 and len(codes) >= 6)

    @staticmethod
    def _is_textbook(text, n_pages=0):
        """A book (or lecture-notes volume) is not a course syllabus: its chapter structure would be read as course
        delivery (Student_55: Kroese's DSML textbook gave Data Science C_struct = 0.90, most of its impact)."""
        t = text.lower()
        score = 0
        score += bool(re.search(r"\bisbn(-1[03])?\b", t)) * 2
        score += len(re.findall(r"\bchapter\s+\d+", t)) >= 8
        score += ("preface" in t) + ("all rights reserved" in t) + ("bibliography" in t or "index" in t[-20000:])
        score += n_pages >= 80
        return score >= 3

    @staticmethod
    def _course_scope(course, text):
        """Return only the part of a programme page that is about this course, or None when it is not found."""
        words = [w for w in re.findall(r"[a-z]+", course.lower()) if len(w) > 2]
        low = text.lower()
        phrase = course.lower()
        hits = [m.start() for m in re.finditer(re.escape(phrase), low)] if phrase in low else []
        if not hits:
            return None
        parts, last = [], -10**9
        for h in hits[:3]:
            if h - last < 1200:
                continue
            parts.append(text[max(0, h - 200):h + 1200]); last = h
        out = "\n".join(parts)
        markers = ("topic", "description", "objective", "outline", "week", "syllabus", "contents", "learning outcome", "course content")
        ok = len(out) >= 400 and all(w in out.lower() for w in words) and sum(m in out.lower() for m in markers) >= 2
        return out if ok else None

    def _process_html_url(self, course, url):
        scraped = self._scrape_course_page(url)
        scoped_used = False
        if scraped and (self._is_programme_page(scraped) or
                        (self._is_degree_url(url) and not self._is_single_syllabus(scraped))):
            scoped = self._course_scope(course, scraped)
            scoped_used = bool(scoped)
            self._log(f"{course}: {url[:60]} is a programme page; " + ("using the section about this course" if scoped else "no course-specific section, skipping it"))
            scraped = scoped
        if scraped:
            f = self._process_text(course, scraped, url, "web")
            if f is not None and scoped_used:
                f["scoped"] = True          # section cut out for THIS course: the same page may legitimately serve other courses
            return f
        return None

    def _process_pdf_path(self, course, path, src):
        vs = build_rag_from_pdf(path, self.embeddings)
        chunks = load_chunks(path)
        if not (vs and chunks):
            return None
        full = "\n".join(c.page_content for c in chunks)
        n_pages = len({c.metadata.get("page") for c in chunks if getattr(c, "metadata", None)})
        if self._is_textbook(full, n_pages) and not self._is_single_syllabus(full[:15000]):
            self._log(f"{course}: PDF is a textbook / book ({n_pages} pages), not a course syllabus -> skipped")
            return None
        if n_pages >= self.LONG_DOC_PAGES:
            # Course files and lecture-note PDFs (Student_62: a 100+ page VJIT 'Coursefile' gave Computer Networks a
            # practical score of 0.05) describe the theory in detail and bury the delivery information. Use only the
            # opening pages, where a course file keeps its syllabus, and only if they read like one.
            head = [c for c in chunks if (getattr(c, "metadata", {}) or {}).get("page", 0) < self.SYLLABUS_PAGES]
            head_text = "\n".join(c.page_content for c in head)
            if not head or not self._is_single_syllabus(head_text):
                self._log(f"{course}: long document ({n_pages} pages) without a syllabus section "
                          f"(lecture notes / course file) -> skipped")
                return None
            self._log(f"{course}: long document ({n_pages} pages); using only the first {self.SYLLABUS_PAGES} "
                      f"pages (syllabus part)")
            chunks, full = head, head_text
            try:
                from langchain_community.vectorstores import Chroma
                vs = Chroma.from_documents(documents=head, embedding=self.embeddings)
            except Exception:
                pass                                            # keep the full index; chunks are already restricted
        if self._is_programme_page(full):                       # degree booklet / scheme of studies, not one syllabus
            scoped = self._course_scope(course, full)
            if not scoped:
                self._log(f"{course}: PDF is a programme booklet with no section on this course -> skipped")
                return None
            self._log(f"{course}: PDF is a programme booklet; using only the section about this course")
            f = self._process_text(course, scoped, src, "web")
            if f is not None:
                f["scoped"] = True
            return f
        try:
            f = extract_features_hybrid(course, self.university, chunks, vs, self.llm,
                                        source_url=src)
        except Exception as e:          # keep the original behaviour as a safety net
            self._log(f"{course}: hybrid RAG error ({type(e).__name__}); using legacy retrieval")
            docs = vs.similarity_search(
                f"Course {course} description objectives outline credit hours", k=5)
            f = self._extract_features_from_context(
                course, "\n".join([d.page_content for d in docs]))
            f["source_url"] = src
        if f is None:
            try:
                from cognet.rag.hybrid import LAST_VERIFICATION as _lv
                why = f": {str(_lv.get('reason', ''))[:140]} (course match {float(_lv.get('course_match', 0)):.2f})"
            except Exception:
                why = ""
            self._log(f"{course}: source rejected by verifier ({src[:80]}){why}")
            return None
        self._log(f"{course}: hybrid RAG ok (confidence {f.get('confidence', 0):.2f}, "
                  f"votes {f.get('n_votes', 0)})")
        self._build_graph(course, chunks)
        if self.graph_store is not None:
            f["graph_features"] = graph_features(self.graph_store, course)
        return f

    def _process_url(self, course, url, url_type):
        if not url:
            return None
        seen = self.__dict__.setdefault("_tried", set())
        if (course, url) in seen:
            self._log(f"{course}: {url[:60]} already tried and rejected for this course; skipping")
            return None
        seen.add((course, url))
        is_pdf = (url_type == 'pdf') or url.lower().split('?')[0].endswith('.pdf')
        if is_pdf:
            path = self._download_pdf(url)
            if path:
                with open(path, 'rb') as f:
                    header = f.read(8)
                if not header.startswith(b'%PDF'):
                    self._log(f"{course}: 'PDF' was actually HTML, scraping...")
                    return self._process_html_url(course, url)
                f = self._process_pdf_path(course, path, self._last_success_url or url)
                if f:
                    return f
                self._log(f"{course}: PDF downloaded but not usable as this course's syllabus")
                return None
            self._log(f"{course}: PDF download failed ({url}), trying HTML")
            return self._process_html_url(course, url)
        return self._process_html_url(course, url)

    def run(self, country, degree, courses, university=None, provided: Optional[Dict[str, dict]] = None):
        """Source order per course: your upload/URL/text -> data/syllabi library -> university site -> GLOBAL web
        (several candidate syllabi from any institution, booklets skipped) -> curated outline -> Wikipedia reference ->
        LLM-drafted outline -> semantic estimate. Each fallback tier is labelled
        in features['source_tier'] so the report never presents a weak source as a verified syllabus."""
        self.university = university
        provided = provided or {}
        prov = next((n for n in ("TAVILY_API_KEY", "SERPER_API_KEY", "BRAVE_API_KEY", "SERPAPI_API_KEY") if self._secret(n)), None)
        self._log("search provider: " + (prov.replace("_API_KEY", "").title() + " (keyed API)" if prov
                                          else "none configured -> DuckDuckGo scraping (often blocked on cloud hosts)"))
        try:
            for c in courses:
                self._log(f"--- Processing '{c}' ---")
                done = None
                if provided.get(c):
                    done = self._process_provided(c, provided[c])
                    self._log(f"{c}: {'SUCCESS (your syllabus)' if done else 'your syllabus could not be read'}")
                lib = self._library_source(c) if not done else None
                curated_lib = lib if (lib and self._is_curated(lib)) else None
                if lib and not curated_lib:
                    done = self._process_library(c, lib, "library")
                    if done:
                        self._log(f"{c}: SUCCESS (your library syllabus)")
                if not done and university:
                    res = self._search_university_domain(c, degree, university, country)
                    if res:
                        self._log(f"{c}: university search -> {res[1]} {res[0][:80]}")
                        done = self._process_url(c, res[0], res[1])
                        if done:
                            done.setdefault("source_tier", "web"); self._log(f"{c}: SUCCESS (university)")
                    else:
                        self._log(f"{c}: no university-domain result")
                if not done:
                    # global tier: real syllabi from ANY institution, several candidates, booklets skipped,
                    # before falling back to the curated outline / Wikipedia / LLM draft
                    done = self._try_global_web(c, degree, country)
                    if done:
                        done.setdefault("source_tier", "web")
                        self._log(f"{c}: SUCCESS (global web syllabus: {str(done.get('source_url', ''))[:70]})")
                if not done and curated_lib:
                    done = self._process_library(c, curated_lib, "curated")
                    if done:
                        self._log(f"{c}: using curated typical outline (no institution page found)")
                if not done:
                    ref = self._wikipedia_text(c)
                    if ref:
                        done = self._process_text(c, ref[1], f"Wikipedia: {ref[0]} (generic reference, not an institution syllabus)", "reference")
                if not done:
                    outline = self._llm_outline(c)
                    if outline:
                        done = self._process_text(c, outline, "LLM-drafted typical outline (unverified)", "llm_outline")
                if not done:
                    self._log(f"{c}: FALLBACK semantic")
                    done = self._apply_semantic_fallback(c)
                    done["source_url"], done["source_tier"] = "Semantic estimation (no content found)", "semantic"
                su = str(done.get("source_url", ""))
                if done.get("source_tier") == "web" and not done.get("scoped") and su in getattr(self, "_used_urls", {}) and self._used_urls[su] != c:
                    self._log(f"{c}: {su[:60]} was already used for {self._used_urls[su]} (not course-specific); trying next source")
                    ref = self._wikipedia_text(c)
                    done = (self._process_library(c, curated_lib, "curated") if curated_lib else None) \
                        or (self._process_text(c, ref[1], f"Wikipedia: {ref[0]} (generic reference, not an institution syllabus)", "reference") if ref else None) \
                        or (lambda o: self._process_text(c, o, "LLM-drafted typical outline (unverified)", "llm_outline") if o else None)(self._llm_outline(c)) \
                        or self._apply_semantic_fallback(c)
                    if "source_url" not in done:
                        done["source_url"], done["source_tier"] = "Semantic estimation (no content found)", "semantic"
                elif done.get("source_tier") == "web":
                    self._used_urls = {**getattr(self, "_used_urls", {}), su: c}
                self.course_features[c] = done

            self.course_features = self._ensure_distinct_features(self.course_features)
            self.is_ready = True
        except Exception as e:
            self.error = e
            self.is_ready = True
            self._log(f"FATAL: {e}")
