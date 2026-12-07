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


def _imports():
    from langchain_community.retrievers import BM25Retriever
    from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
    from langchain.retrievers.document_compressors import CrossEncoderReranker
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder
    return BM25Retriever, EnsembleRetriever, ContextualCompressionRetriever, \
        CrossEncoderReranker, HuggingFaceCrossEncoder


def build_hybrid_retriever(chunks, vectorstore, k_candidates: int = 12, top_n: int = 5,
                           use_reranker: bool = True, rerank_model: str = "BAAI/bge-reranker-base"):
    BM25Retriever, EnsembleRetriever, CCR, CrossEncoderReranker, HFCE = _imports()
    dense = vectorstore.as_retriever(search_kwargs={"k": k_candidates})
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = k_candidates
    hybrid = EnsembleRetriever(retrievers=[bm25, dense], weights=[0.4, 0.6])
    if not use_reranker:
        return hybrid
    try:
        reranker = CrossEncoderReranker(model=HFCE(model_name=rerank_model), top_n=top_n)
        return CCR(base_compressor=reranker, base_retriever=hybrid)
    except Exception:          # offline / model not downloadable -> still hybrid
        return hybrid


def tag_chunks(chunks, course: str, source_url: str):
    for c in chunks:
        c.metadata.update({"course": course, "source_url": source_url})
    return chunks


# ----- source verification ------------------------------------------------------------------
def verify_source(course: str, university: Optional[str], docs, llm) -> Dict:
    """Cheap relevance grader. Reject syllabi of the wrong course/university before scoring."""
    sample = "\n---\n".join(d.page_content[:600] for d in docs[:3])
    prompt = (f"Course wanted: {course}\nUniversity wanted: {university or 'any'}\n\n"
              f"Document excerpts:\n{sample}\n\n"
              'Is this document the syllabus/outline of that course? Reply STRICT JSON '
              '{"is_match": true|false, "course_match": 0-1, "university_match": 0-1, "reason": "..."}')
    try:
        raw = llm.invoke(prompt).content
        j = json.loads(re.search(r"\{.*\}", raw, re.S).group())
        j["accept"] = bool(j.get("is_match")) and float(j.get("course_match", 0)) >= 0.6
        return j
    except Exception:
        return {"accept": True, "reason": "verifier failed -> accepted by default"}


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
    check = verify_source(course, university, evidence["C_struct"] + evidence["C_prac"], llm)
    if not check["accept"]:
        return None
    feats = score_with_evidence(course, evidence, llm)
    feats["source_url"] = source_url
    feats["verification"] = check
    return feats
