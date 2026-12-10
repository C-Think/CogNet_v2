"""
cognet/rag/hybrid.py  --  drop-in upgrade for BackgroundRAGPreparer._extract_features_from_context

What changes vs. the current code
  1. Chunks keep metadata (course, source_url, page) and are split on structure-friendly separators
  2. Hybrid retrieval  = BM25 (exact terms: "lab", "credit hours") + dense vectors, then cross-encoder rerank
  3. One focused query PER FEATURE instead of one generic query + context[:2000]
  4. Source verification (CRAG-style): is this document really about this course / university?
  5. Evidence-grounded scoring: each score comes with a supporting quote; 3 votes -> median + spread
  6. Returns provenance so the XAI layer can show "why C_prac = 0.7"

NOTE: LangChain import paths move between versions. Adjust the imports in _imports() if needed.
This file was syntax-checked only; it needs your LangChain environment (and an API key) to run.
"""
import json
import re
import statistics
from typing import Dict, List, Optional

# ----- feature-specific retrieval queries ------------------------------------------------
FEATURE_QUERIES: Dict[str, List[str]] = {
    "C_vis": ["diagrams figures charts visualization animations slides illustrations",
              "graphical tools simulation visual aids textbook figures"],
    "C_prac": ["lab practical hands-on programming assignments projects implementation",
               "laboratory sessions tools software exercises credit hours lab"],
    "C_struct": ["weekly schedule week 1 week 2 topics sequence prerequisites",
                 "course outline learning outcomes assessment breakdown sequence of topics"],
    "credit_hours": ["credit hours 3+0 3+1 lecture lab contact hours"],
}

SCORING_RUBRIC = """Score the course on three 0-1 scales using ONLY the evidence below.
C_vis    : how much teaching relies on diagrams/figures/visual material (0 none, 1 mostly visual)
C_prac   : how much is hands-on (labs, projects, programming)             (0 none, 1 mostly practical)
C_struct : how clearly sequenced/organised (weekly plan, prerequisites)    (0 none, 1 fully step-by-step)
Return STRICT JSON: {"C_vis": x, "C_prac": x, "C_struct": x,
 "evidence": {"C_vis": "<short quote>", "C_prac": "<short quote>", "C_struct": "<short quote>"},
 "confidence": <0-1>}
If the evidence for a scale is missing, use 0.5 and put "none" as its quote."""


def _tok(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class _SimpleHybrid:
    """BM25 + dense retrieval fused with reciprocal-rank fusion, optional cross-encoder rerank.
    Self-contained: it does not depend on LangChain's retriever classes, whose import paths change between
    versions (that drift made the old build fail with ModuleNotFoundError on Streamlit Cloud)."""

    def __init__(self, chunks, vectorstore, k_candidates=12, top_n=5, reranker=None, weights=(0.4, 0.6)):
        import math
        from collections import Counter
        self.chunks, self.vs, self.k, self.top_n, self.rr, self.w = list(chunks), vectorstore, k_candidates, top_n, reranker, weights
        self.tokens = [_tok(c.page_content) for c in self.chunks]
        self.df = Counter(t for toks in self.tokens for t in set(toks))
        self.N = max(1, len(self.tokens))
        self.avg = sum(len(t) for t in self.tokens) / self.N or 1.0
        self._math = math

    def _bm25(self, query):
        q, k1, b, out = _tok(query), 1.5, 0.75, []
        for i, toks in enumerate(self.tokens):
            if not toks:
                continue
            tf, sc = {}, 0.0
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t in set(q):
                if t in tf:
                    idf = self._math.log(1 + (self.N - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    sc += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(toks) / self.avg))
            if sc > 0:
                out.append((sc, i))
        return [i for _, i in sorted(out, reverse=True)[:self.k]]

    def invoke(self, query):
        ranked = {}
        for r, i in enumerate(self._bm25(query)):
            ranked[i] = ranked.get(i, 0.0) + self.w[0] / (60 + r)
        try:
            dense = self.vs.similarity_search(query, k=self.k)
        except Exception:
            dense = []
        index = {c.page_content: i for i, c in enumerate(self.chunks)}
        for r, d in enumerate(dense):
            i = index.get(d.page_content)
            if i is not None:
                ranked[i] = ranked.get(i, 0.0) + self.w[1] / (60 + r)
        docs = [self.chunks[i] for i, _ in sorted(ranked.items(), key=lambda x: -x[1])[:self.k]]
        if self.rr and docs:
            try:
                scores = self.rr.predict([(query, d.page_content) for d in docs])
                docs = [d for _, d in sorted(zip(scores, docs), key=lambda x: -x[0])]
            except Exception:
                pass
        return docs[:self.top_n]


def build_hybrid_retriever(chunks, vectorstore, k_candidates: int = 12, top_n: int = 5,
                           use_reranker: bool = True, rerank_model: str = "BAAI/bge-reranker-base"):
    rr = None
    if use_reranker:
        try:
            from sentence_transformers import CrossEncoder
            rr = CrossEncoder(rerank_model)
        except Exception:          # not installed / offline -> hybrid without rerank
            rr = None
    return _SimpleHybrid(chunks, vectorstore, k_candidates, top_n, rr)


def tag_chunks(chunks, course: str, source_url: str):
    for c in chunks:
        c.metadata.update({"course": course, "source_url": source_url})
    return chunks


# ----- source verification ------------------------------------------------------------------
LAST_VERIFICATION: Dict = {}


def verify_source(course: str, university: Optional[str], docs, llm, header_docs=None) -> Dict:
    """Relevance grader: is this document a syllabus/outline of THIS COURSE (at any institution)?

    The old prompt asked whether it was the syllabus of the course AT the user's university and accepted only on
    is_match, so genuine syllabi from other universities were rejected (Student_56: William & Mary, UMass, Arizona and
    TAMU-SA Software Engineering syllabi all rejected for a Bahria student). The university is now recorded
    (university_match) but not required: the source label already says Regional / International. The excerpt also
    includes the document's first page, where the course title and code usually are."""
    head = "\n".join(d.page_content[:900] for d in (header_docs or [])[:2])
    sample = "\n---\n".join(d.page_content[:600] for d in docs[:3])
    prompt = (f"Course wanted: {course}\n"
              f"Student's university (for information only; a syllabus from ANOTHER university is acceptable): "
              f"{university or 'any'}\n\n"
              f"First page of the document:\n{head}\n\nOther excerpts:\n{sample}\n\n"
              "Question: is this document the syllabus, course outline or course page of a course on this subject "
              "(same subject; the title or code may differ, e.g. 'CSci 435 Software Engineering')? It is NOT a match if "
              "it is a textbook, a degree/programme booklet listing many courses, a commercial bootcamp or "
              "training-company course (not taught at a university or college), or a different subject.\n"
              'Reply STRICT JSON {"is_syllabus": true|false, "course_match": 0-1, "university_match": 0-1, '
              '"reason": "..."}')
    try:
        raw = llm.invoke(prompt).content
        j = json.loads(re.search(r"\{.*\}", raw, re.S).group())
        is_syl = j.get("is_syllabus", j.get("is_match", False))
        j["accept"] = bool(is_syl) and float(j.get("course_match", 0)) >= 0.6
    except Exception:
        j = {"accept": True, "reason": "verifier failed -> accepted by default"}
    LAST_VERIFICATION.clear()
    LAST_VERIFICATION.update(j)
    return j


# ----- retrieval + scoring --------------------------------------------------------------------
def retrieve_evidence(course: str, retriever) -> Dict[str, List]:
    """One focused retrieval per feature; de-duplicated."""
    out = {}
    for feat, qs in FEATURE_QUERIES.items():
        seen, docs = set(), []
        for q in qs:
            for d in retriever.invoke(f"{course} {q}"):
                key = d.page_content[:120]
                if key not in seen:
                    seen.add(key)
                    docs.append(d)
        out[feat] = docs[:4]
    return out


def _clip01(x, lo=0.0):
    try:
        return max(lo, min(1.0, float(x)))
    except Exception:
        return 0.5


def score_with_evidence(course: str, evidence: Dict[str, List], llm, n_votes: int = 3) -> Dict:
    ctx = ""
    for feat in ("C_vis", "C_prac", "C_struct"):
        ctx += f"\n[{feat} evidence]\n" + "\n".join(d.page_content[:500] for d in evidence.get(feat, []))
    votes = []
    for _ in range(n_votes):
        try:
            raw = llm.invoke(f"{SCORING_RUBRIC}\n\nCourse: {course}\n{ctx}").content
            votes.append(json.loads(re.search(r"\{.*\}", raw, re.S).group()))
        except Exception:
            continue
    if not votes:
        return {"C_vis": 0.5, "C_prac": 0.5, "C_struct": 0.5, "confidence": 0.0,
                "spread": {}, "evidence": {}, "n_votes": 0}
    res, spread = {}, {}
    for f in ("C_vis", "C_prac", "C_struct"):
        vals = [_clip01(v.get(f, 0.5)) for v in votes]
        res[f] = statistics.median(vals)
        spread[f] = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
    res["spread"] = spread                       # feed this into the causal layer as measurement-noise check
    res["confidence"] = statistics.mean(_clip01(v.get("confidence", 0.5)) for v in votes) * \
        (1 - min(1.0, max(spread.values())))
    res["evidence"] = votes[0].get("evidence", {})
    res["n_votes"] = len(votes)
    res["credit_hours"] = extract_credit_hours(course, evidence.get("credit_hours", []))
    return res


def extract_credit_hours(course: str, docs) -> str:
    text = " ".join(d.page_content for d in docs)
    for pat in [r"(\d+)\s*\+\s*(\d+)", r"Credit Hours?\s*:?\s*(\d+)\s*\(?(\d+)\s*[-,+]\s*(\d+)"]:
        m = re.search(pat, text, re.I)
        if m:
            g = m.groups()
            return f"{g[0]}+{g[1]}" if len(g) == 2 else f"{g[1]}+{g[2]}"
    return "Unknown"


def extract_features_hybrid(course, university, chunks, vectorstore, llm, source_url="") -> Optional[Dict]:
    """Single entry point. Returns None if the source is rejected (caller tries next URL)."""
    chunks = tag_chunks(chunks, course, source_url)
    retriever = build_hybrid_retriever(chunks, vectorstore)
    evidence = retrieve_evidence(course, retriever)
    check = verify_source(course, university, evidence["C_struct"] + evidence["C_prac"], llm, header_docs=chunks[:2])
    if not check["accept"]:
        return None
    feats = score_with_evidence(course, evidence, llm)
    feats["source_url"] = source_url
    feats["verification"] = check
    return feats
