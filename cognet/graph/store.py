"""
cognet/graph/store.py  --  Graph RAG for course knowledge (replaces the hand-built NetworkX cognitive graph)

Schema
  (Course)-[COVERS]->(Topic)            (Topic)-[PREREQUISITE_OF]->(Topic)
  (Topic)-[DELIVERED_VIA]->(Modality)   (Course)-[ASSESSED_BY]->(Assessment)
  (Modality)-[SUPPORTS]->(Pole)         # Pole in {Visual, Sensing, Active, Global, ...}

Two interchangeable stores
  * InMemoryGraphStore : no server needed (dev / tests / demo)
  * Neo4jGraphStore    : persistent + Cypher + vector index (production / thesis experiments)

Graph-derived course features (replace the LLM-guessed C_vis / C_prac / C_struct):
  C_vis    = share of topics delivered via visual modalities
  C_prac   = share of topics delivered via hands-on modalities (+ lab/project assessments)
  C_struct = share of topics that sit in a prerequisite chain or have a weekly position
Every value has an evidence path, so the XAI layer can show *why*.

IMPORTANT: the dataset's C_* have their own scale. Use calibrate_to_dataset() so graph features
live on the same scale as the data the causal model was trained on.

Tested: InMemoryGraphStore, feature computation, retrieval, calibration (see __main__).
Not tested here: Neo4jGraphStore, LLM triple extraction (need a server / API key).
"""
import json
import math
import re
from collections import defaultdict, deque
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

Triple = Tuple[str, str, str, str, str]   # (head, head_type, relation, tail, tail_type)

VISUAL_MODALITIES = {"diagram", "visualization", "animation", "figure", "chart", "slides", "video",
                     "simulation", "graphical", "illustration"}
HANDS_ON_MODALITIES = {"lab", "project", "programming", "hands-on", "practical", "exercise",
                       "workshop", "implementation", "case study", "assignment"}
POLE_OF_MODALITY = {**{m: "Visual" for m in VISUAL_MODALITIES},
                    **{m: "Sensing" for m in HANDS_ON_MODALITIES}}


def _n(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


# ======================================================================= stores
class InMemoryGraphStore:
    def __init__(self):
        self.nodes: Dict[str, str] = {}                   # name -> type
        self.out = defaultdict(list)                      # head -> [(rel, tail)]
        self.inc = defaultdict(list)                      # tail -> [(rel, head)]
        self.meta: Dict[Tuple[str, str, str], dict] = {}  # (h, r, t) -> {source, page}

    def add_triples(self, triples: Iterable[Triple], source: str = ""):
        for h, ht, r, t, tt in triples:
            h, t, r = _n(h), _n(t), r.upper()
            if h == t:
                continue                    # self-loop (Student_66: 'visualization delivered via visualization')
            self.nodes.setdefault(h, ht)
            self.nodes.setdefault(t, tt)
            if (r, t) not in self.out[h]:
                self.out[h].append((r, t))
                self.inc[t].append((r, h))
                self.meta[(h, r, t)] = {"source": source}

    def topics(self, course: str) -> List[str]:
        return [t for r, t in self.out[_n(course)] if r == "COVERS"]

    def modalities(self, topic: str) -> List[str]:
        return [t for r, t in self.out[_n(topic)] if r == "DELIVERED_VIA"]

    def in_prereq_chain(self, topic: str) -> bool:
        """Structured = in a prerequisite chain OR placed in a numbered week/unit of the schedule."""
        tp = _n(topic)
        return any(r in ("PREREQUISITE_OF", "SCHEDULED_IN") for r, _ in self.out[tp]) or \
            any(r == "PREREQUISITE_OF" for r, _ in self.inc[tp])

    def assessments(self, course: str) -> List[str]:
        return [t for r, t in self.out[_n(course)] if r == "ASSESSED_BY"]

    def neighborhood(self, seeds: List[str], hops: int = 2, relation_weight: Optional[Dict[str, float]] = None):
        """BFS; returns [(head, rel, tail, score)] with score decaying by hop and boosted by relation weight."""
        relation_weight = relation_weight or {}
        seen, edges = set(), []
        q = deque((_n(s), 0) for s in seeds if _n(s) in self.nodes)
        visited = {s for s, _ in q}
        seed_set = {s for s, _ in q}
        while q:
            node, d = q.popleft()
            if d >= hops or (self.nodes.get(node) == "Course" and node not in seed_set):
                continue
            for r, t in self.out[node]:
                edges.append((node, r, t, relation_weight.get(r, 1.0) / (d + 1)))
                if t not in visited:
                    visited.add(t); q.append((t, d + 1))
            if self.nodes.get(node) in ("Modality", "Assessment", "Week"):
                continue        # shared hubs ('lecture', 'project'): never walk back out into other courses' topics
            for r, h in self.inc[node]:
                if self.nodes.get(h) == "Course" and h not in seed_set:
                    continue    # a topic shared with another course ('large language models'): keep graphs separate
                edges.append((h, r, node, relation_weight.get(r, 1.0) / (d + 1)))
                if h not in visited:
                    visited.add(h); q.append((h, d + 1))
        uniq = {(h, r, t): s for h, r, t, s in sorted(edges, key=lambda e: e[3])}
        return sorted(((h, r, t, s) for (h, r, t), s in uniq.items()), key=lambda e: -e[3])


class Neo4jGraphStore:
    """Same interface as InMemoryGraphStore on Neo4j. pip install neo4j"""

    def __init__(self, uri: str, user: str, password: str):
        from neo4j import GraphDatabase
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def _run(self, q, **kw):
        with self.driver.session() as s:
            return [r.data() for r in s.run(q, **kw)]

    def add_triples(self, triples: Iterable[Triple], source: str = ""):
        for h, ht, r, t, tt in triples:
            if _n(h) == _n(t):
                continue
            rel = re.sub(r"[^A-Z_]", "", r.upper())
            self._run(f"MERGE (a:Entity {{name:$h}}) SET a.type=$ht "
                      f"MERGE (b:Entity {{name:$t}}) SET b.type=$tt "
                      f"MERGE (a)-[e:{rel}]->(b) SET e.source=$src",
                      h=_n(h), ht=ht, t=_n(t), tt=tt, src=source)

    def topics(self, course):
        return [r["t"] for r in self._run(
            "MATCH (:Entity {name:$c})-[:COVERS]->(t:Entity) RETURN t.name AS t", c=_n(course))]

    def modalities(self, topic):
        return [r["m"] for r in self._run(
            "MATCH (:Entity {name:$t})-[:DELIVERED_VIA]->(m:Entity) RETURN m.name AS m", t=_n(topic))]

    def in_prereq_chain(self, topic):
        return bool(self._run("MATCH (t:Entity {name:$t})-[:PREREQUISITE_OF]-() RETURN 1 LIMIT 1", t=_n(topic)))

    def assessments(self, course):
        return [r["a"] for r in self._run(
            "MATCH (:Entity {name:$c})-[:ASSESSED_BY]->(a:Entity) RETURN a.name AS a", c=_n(course))]

    def neighborhood(self, seeds, hops=2, relation_weight=None):
        rows = self._run(
            f"MATCH p=(s:Entity)-[*1..{int(hops)}]-(x:Entity) WHERE s.name IN $seeds "
            "UNWIND relationships(p) AS e RETURN DISTINCT startNode(e).name AS h, type(e) AS r, "
            "endNode(e).name AS t", seeds=[_n(s) for s in seeds])
        w = relation_weight or {}
        seeds_n = {_n(s) for s in seeds}
        return [(r["h"], r["r"], r["t"], w.get(r["r"], 1.0)) for r in rows
                if not (r["r"] in ("COVERS", "ASSESSED_BY") and r["h"] not in seeds_n)]


# ======================================================================= extraction
TRIPLE_PROMPT = """Extract a course knowledge graph from the syllabus text.
Return STRICT JSON list of [head, head_type, relation, tail, tail_type] using ONLY these relations:
 COVERS          (Course -> Topic)          one per main topic, short names (max 5 words)
 PREREQUISITE_OF (Topic -> Topic)           only if the text says one topic is needed before another
 DELIVERED_VIA   (Topic -> Modality)        EVERY topic needs at least one; choose from:
                 lecture, diagram, visualization, animation, simulation, lab, programming, project, case study, discussion
 ASSESSED_BY     (Course -> Assessment)     choose from: quiz, assignment, midterm, final exam, project, lab, presentation
Head/tail types are exactly: Course, Topic, Modality, Assessment.
Use lecture when the text gives no sign of another delivery mode. Do not invent topics that are not in the text.
Course name: {course}
Text:
{text}"""

# ----- deterministic enrichment: keyword evidence from the syllabus text itself (no LLM, reproducible)
MODALITY_KEYWORDS = {
    "lab": ("lab ", "laboratory", "practical session", "hands-on", "hands on"),
    "programming": ("programming", "implement", "python", "coding", "code "),
    "project": ("project", "capstone", "case study"),
    "diagram": ("diagram", "figure", "graph ", "chart", "illustrat"),
    "visualization": ("visuali", "plot", "dashboard", "animation", "simulation"),
    "lecture": ("lecture", "introduction", "overview", "theory", "concepts"),
}
ASSESSMENT_KEYWORDS = {
    "quiz": ("quiz",), "assignment": ("assignment", "homework"), "midterm": ("midterm", "mid-term", "mid term", "sessional"),
    "final exam": ("final exam", "end-term", "end term", "final term", "endterm"), "project": ("project",),
    "lab": ("lab ", "laboratory"), "presentation": ("presentation",),
}
_WEEK_RE = re.compile(r"\b(?:week|wk|unit|module)\s*[-:#]?\s*(\d{1,2})\b", re.I)


def _topic_lines(topic: str, text: str) -> List[str]:
    words = [w for w in re.findall(r"[a-z]{4,}", topic.lower())][:4]
    if not words:
        return []
    need = max(1, math.ceil(0.6 * len(words)))
    lines = []
    for ln in text.split("\n"):                              # syllabus rows are lines; only long lines are cut into sentences
        lines += re.split(r"(?<=[.;])\s", ln) if len(ln) > 220 else [ln]
    return [ln for ln in lines if sum(w in ln.lower() for w in words) >= need]


def rule_based_topic_triples(course: str, texts: List[str], max_topics: int = 40) -> List[Triple]:
    """Deterministic backbone, independent of the LLM: 'Week N: a; b; c' and 'Topics: a, b, c' lines become
    (Course)-COVERS->(Topic) and (Topic)-SCHEDULED_IN->(Week). The LLM extractor then adds prerequisites and
    finer structure; this keeps the graph non-empty and reproducible when the LLM returns nothing or noise."""
    out: List[Triple] = []
    seen = set()
    blob = "\n".join(texts)
    for ln in re.split(r"[\n]+|(?<=[.])\s+(?=Week\s*\d)", blob):
        m = re.match(r"\s*(?:[-*\u2022]\s*)?(?:week|wk)\s*(\d+)\s*[:\-\u2013]\s*(.+)", ln, re.I)
        topics_part, wk = (m.group(2), int(m.group(1))) if m else (None, None)
        if topics_part is None:
            m2 = re.match(r"\s*(?:main\s+)?(?:topics?|contents?|units?)\s*[:\-]\s*(.+)", ln, re.I)
            if not m2:
                continue
            topics_part = m2.group(1)
        for tp in re.split(r"[;,]|\band\b(?=\s+[A-Z])", topics_part):
            tp = re.sub(r"\s+", " ", tp).strip(" .:-").lower()
            if not (3 <= len(tp) <= 60) or tp in seen or len(tp.split()) > 8:
                continue
            seen.add(tp)
            out.append((course, "Course", "COVERS", tp, "Topic"))
            if wk:
                out.append((tp, "Topic", "SCHEDULED_IN", f"week {wk}", "Week"))
            if len(seen) >= max_topics:
                return out
    return out


def enrich_course_graph(store, course: str, texts: List[str]) -> int:
    """Add DELIVERED_VIA / ASSESSED_BY / SCHEDULED_IN triples found by keyword evidence in the syllabus text.
    Only adds edges the text supports; topics with no evidence keep a plain 'lecture' modality."""
    blob = "\n".join(texts)
    new: List[Triple] = []
    low = blob.lower() + " "
    for a, kws in ASSESSMENT_KEYWORDS.items():
        if any(k in low for k in kws):
            new.append((course, "Course", "ASSESSED_BY", a, "Assessment"))
    for t in store.topics(course):
        lines = _topic_lines(t, blob)
        text = (" ".join(lines)).lower() + " "
        found = [m for m, kws in MODALITY_KEYWORDS.items() if m != "lecture" and any(k in text for k in kws)]
        for m in found[:2]:
            new.append((t, "Topic", "DELIVERED_VIA", m, "Modality"))
        if not store.modalities(t) and not found:
            new.append((t, "Topic", "DELIVERED_VIA", "lecture", "Modality"))
        wk = next((m.group(1) for ln in lines for m in [_WEEK_RE.search(ln)] if m), None)
        if wk:
            new.append((t, "Topic", "SCHEDULED_IN", f"week {int(wk)}", "Week"))
    before = len(getattr(store, "meta", {}))
    store.add_triples(new, source=course)
    return len(getattr(store, "meta", {})) - before


def triples_table(store, course: str, profile: Dict[str, float], top_k: int = 12, hops: int = 2) -> List[Dict]:
    """Every fact around the course as a row: head, type, relation, tail, type, probability p, flow and 'retrieved' flag."""
    rows, att = retrieve_with_scores(store, course, profile, hops=hops, top_k=top_k)
    retrieved = {(r["head"], r["rel"], r["tail"]) for r in rows}
    nodes = getattr(store, "nodes", {})
    out = []
    for h, r, t in att["edges"]:
        k = (h, r, t)
        out.append({"head": h, "head_type": nodes.get(h, ""), "relation": r, "tail": t, "tail_type": nodes.get(t, ""),
                    "p": round(att["edge_prob"][k], 4), "flow": round(att["edge_score"][k], 4),
                    "retrieved": k in retrieved})
    return sorted(out, key=lambda x: -x["flow"])


def entity_counts(store, course: str, hops: int = 2) -> Dict[str, int]:
    att = graph_attention(store, course, {"visual": .5, "sensing": .5, "active": .5, "global": .5}, hops=hops + 1)
    nodes = getattr(store, "nodes", {})
    cnt: Dict[str, int] = {}
    for n in att["nodes"]:
        ty = nodes.get(n, "Entity")
        cnt[ty] = cnt.get(ty, 0) + 1
    return cnt


def extract_triples(course: str, chunks: List[str], llm) -> List[Triple]:
    """LLM triple extraction (or swap in langchain_experimental LLMGraphTransformer)."""
    triples: List[Triple] = []
    for ch in chunks:
        try:
            raw = llm.invoke(TRIPLE_PROMPT.format(course=course, text=ch[:1800])).content
            data = json.loads(re.search(r"\[.*\]", raw, re.S).group())
            for t in data:
                if len(t) == 5:
                    triples.append(tuple(t))
        except Exception:
            continue
    return triples


# ======================================================================= schema sanitising
_SCHEMA = {  # relation -> (allowed head types, allowed tail types)
    "COVERS": ({"Course"}, {"Topic"}),
    "DELIVERED_VIA": ({"Topic"}, {"Modality"}),
    "PREREQUISITE_OF": ({"Topic", "Course"}, {"Topic", "Course"}),
    "ASSESSED_BY": ({"Course"}, {"Assessment"}),
    "SCHEDULED_IN": ({"Topic"}, {"Week"}),
}


_MODALITY_NAMES = None   # filled lazily (MODALITY_KEYWORDS is defined above)


def _modality_names():
    return set(MODALITY_KEYWORDS) | VISUAL_MODALITIES | HANDS_ON_MODALITIES | {"lecture"}


def sanitize_triples(course: str, triples: Iterable[Triple]) -> List[Triple]:
    """Drop triples that break the schema (e.g. a course covering itself, a lab typed as Assessment)
    and pin every 'Course' head/tail to the one course being processed."""
    global _MODALITY_NAMES
    if _MODALITY_NAMES is None:
        _MODALITY_NAMES = {_n(m) for m in _modality_names()}
    c = _n(course)
    out, seen = [], set()
    for h, ht, r, t, tt in triples:
        try:
            h, t, r = str(h).strip(), str(t).strip(), str(r).upper().strip()
            ht, tt = str(ht).strip().title(), str(tt).strip().title()
        except Exception:
            continue
        if not h or not t or r not in _SCHEMA:
            continue
        if ht == "Course":
            h = course
        if tt == "Course":
            t = course
        if _n(h) == _n(t):
            continue
        hs, ts = _SCHEMA[r]
        if ht not in hs or tt not in ts:
            continue
        # A TOPIC called 'visualization' or 'programming' would share the node of the delivery mode of the same
        # name (Student_66: 'data science covers visualization' was typed Modality and looped onto itself).
        if tt == "Topic" and _n(t) in _MODALITY_NAMES:
            t = f"{t} (topic)"
        if ht == "Topic" and _n(h) in _MODALITY_NAMES:
            h = f"{h} (topic)"
        if ht == "Topic" and _n(h) == c or tt == "Topic" and _n(t) == c:
            continue                                   # topic named like the course -> name collision
        key = (_n(h), r, _n(t))
        if key in seen:
            continue
        seen.add(key)
        out.append((h, ht, r, t, tt))
    return _merge_truncated_topics(_clean_topic_names(out))


# Course-policy / logistics text that syllabi contain but that is not course CONTENT (Student_60: an AI-use policy
# produced 'generative ai policy', 'ai brainstorming', 'citation assistance', 'grammar and style checking' as topics).
_POLICY_PHRASES = ("generative ai policy", "ai policy", "use of ai", "ai tools", "ai brainstorming", "brainstorming",
                   "citation assistance", "grammar and style", "research assistance", "concept understanding",
                   "academic integrity", "academic honesty", "honor code", "plagiarism", "attendance",
                   "office hours", "late submission", "late policy", "grading policy", "grading scale",
                   "accommodation", "disability services", "course logistics", "course policies", "makeup exam",
                   "make-up exam", "contact information", "textbook", "required reading", "course schedule")


def _is_policy_topic(name: str) -> bool:
    n = _n(name)
    return any(p in n for p in _POLICY_PHRASES)


_PLACEHOLDER = re.compile(r"^(chapter|chapters|ch|lecture|lec|week|unit|module|part|section|session|topic|day|class)"
                          r"\s*[\divx]+(\s*[-–&,]\s*[\divx]+)*$")


def _topic_key(name: str) -> str:
    """Canonical key so spelling variants collapse: 'software life cycle' == 'software lifecycle',
    'requirement analysis' == 'requirements analysis'."""
    words = re.findall(r"[a-z0-9]+", name.lower())
    words = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]
    # word-form variants: 'data scientist skill sets' == 'data science skill sets',
    # 'computer networking' == 'computer network'. Every word must match, so different topics stay separate.
    words = [w[:-4] + "ce" if w.endswith("tist") and len(w) > 6 else
             w[:-3] if w.endswith("ing") and len(w) > 7 else w for w in words]
    return "".join(words)


def _clean_topic_names(triples: List[Triple]) -> List[Triple]:
    """Schedule tables leak placeholder 'topics' ('chapter 10', 'week 3') and numbered duplicates
    ('4: regular expressions', '12: introductions to turing machines'); variants differ only by spacing, plural or
    a Unicode hyphen. Strip leading numbering, drop placeholders, normalise hyphens, merge variants to one name,
    and type ASSESSED_BY targets as Assessment."""
    def clean(name):
        x = str(name).replace("\u2010", "-").replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
        x = re.sub(r"^\s*(\d+(\.\d+)*|[ivx]+)\s*[:.)\-]\s*", "", x, flags=re.I)      # '4: regular expressions'
        x = re.sub(r"^\s*(chapter|lecture|week|unit|module)\s*\d+\s*[:.\-]\s*", "", x, flags=re.I)
        return re.sub(r"\s+", " ", x).strip()

    staged = []
    for h, ht, r, t, tt in triples:
        if ht == "Topic":
            h = clean(h)
        if tt == "Topic":
            t = clean(t)
        if r == "ASSESSED_BY":
            tt = "Assessment"
        if (ht == "Topic" and (not h or _PLACEHOLDER.match(_n(h)) or _is_policy_topic(h))) or \
           (tt == "Topic" and (not t or _PLACEHOLDER.match(_n(t)) or _is_policy_topic(t))):
            continue
        staged.append((h, ht, r, t, tt))
    first = {}                                   # canonical key -> first spelling seen (keeps syllabus wording)
    for h, ht, r, t, tt in staged:
        for x, ty in ((h, ht), (t, tt)):
            if ty == "Topic":
                first.setdefault(_topic_key(x), x)
    out, seen = [], set()
    for h, ht, r, t, tt in staged:
        h2 = first.get(_topic_key(h), h) if ht == "Topic" else h
        t2 = first.get(_topic_key(t), t) if tt == "Topic" else t
        k = (_n(h2), r, _n(t2))
        if k in seen or _n(h2) == _n(t2):
            continue
        seen.add(k)
        out.append((h2, ht, r, t2, tt))
    return out


def _merge_truncated_topics(triples: List[Triple]) -> List[Triple]:
    """Text chunks are cut mid-word, so extraction can produce 'transport lay' next to 'transport layer' or
    'propositional a' next to 'propositional and first-order logic'. A topic whose name is a strict prefix of another
    topic's name AND ends inside a word is a fragment: it is renamed to the longest such full topic, then duplicates
    are dropped."""
    names = {_n(x) for h, ht, r, t, tt in triples for x, ty in ((h, ht), (t, tt)) if ty == "Topic"}
    ren = {}
    for a in names:
        longer = [b for b in names if b != a and b.startswith(a) and len(b) > len(a) and b[len(a)].isalnum()]
        if longer:
            ren[a] = min(longer, key=len)          # the nearest completion ('transport lay' -> 'transport layer')
    if not ren:
        return triples
    out, seen = [], set()
    for h, ht, r, t, tt in triples:
        h2 = ren.get(_n(h), h) if ht == "Topic" else h
        t2 = ren.get(_n(t), t) if tt == "Topic" else t
        k = (_n(h2), r, _n(t2))
        if k in seen or _n(h2) == _n(t2):
            continue
        seen.add(k)
        out.append((h2, ht, r, t2, tt))
    return out


# ======================================================================= graph-derived features
def graph_features(store, course: str) -> Dict:
    topics = store.topics(course)
    if not topics:
        return {"C_vis": None, "C_prac": None, "C_struct": None, "n_topics": 0, "evidence": {}}
    vis, prac, struct = [], [], []
    for t in topics:
        mods = {m for m in store.modalities(t)}
        if mods & VISUAL_MODALITIES:
            vis.append(t)
        if mods & HANDS_ON_MODALITIES:
            prac.append(t)
        if store.in_prereq_chain(t):
            struct.append(t)
    n = len(topics)
    assess = {_n(a) for a in store.assessments(course)}
    hands_on_assess = len(assess & HANDS_ON_MODALITIES) / max(1, len(assess)) if assess else 0.0
    return {
        "C_vis": len(vis) / n,
        "C_prac": 0.8 * len(prac) / n + 0.2 * hands_on_assess,
        "C_struct": len(struct) / n,
        "n_topics": n,
        "evidence": {"C_vis": vis[:5], "C_prac": prac[:5], "C_struct": struct[:5]},   # shown in XAI panel
    }


def calibrate_to_dataset(graph_vals: Dict[str, List[float]], dataset_df) -> Dict[str, List[float]]:
    """Quantile-map graph features (many courses) onto the dataset's C_* distributions so the
    causal model sees values on the scale it was trained on. Needs >= ~15 courses to be meaningful."""
    out = {}
    for f, vals in graph_vals.items():
        v = np.asarray(vals, float)
        ranks = (v.argsort().argsort() + 0.5) / len(v)
        out[f] = list(np.quantile(dataset_df[f].to_numpy(float), ranks))
    return out


# ======================================================================= retrieval
PROFILE_RELATION_WEIGHTS = {  # which edges matter more for which dominant pole
    "Visual":  {"DELIVERED_VIA": 1.5},
    "Sensing": {"DELIVERED_VIA": 1.5, "ASSESSED_BY": 1.3},
    "Global":  {"PREREQUISITE_OF": 1.5, "COVERS": 1.2},
    "Active":  {"ASSESSED_BY": 1.4},
}


def relation_weights_for(profile: Dict[str, float]) -> Dict[str, float]:
    w: Dict[str, float] = defaultdict(lambda: 1.0)
    poles = {"Visual": profile.get("visual", .5), "Sensing": profile.get("sensing", .5),
             "Active": profile.get("active", .5), "Global": profile.get("global", .5)}
    for pole, score in poles.items():
        for rel, wt in PROFILE_RELATION_WEIGHTS[pole].items():
            w[rel] = max(w[rel], 1 + (wt - 1) * score)
    return dict(w)


def _edge_weight(rel: str, tail: str, profile: Dict[str, float], rw: Dict[str, float]) -> float:
    w = rw.get(rel, 1.0)
    if rel == "DELIVERED_VIA":
        if tail in VISUAL_MODALITIES:
            w *= 0.5 + profile.get("visual", .5)
        elif tail in HANDS_ON_MODALITIES:
            w *= 0.5 + profile.get("sensing", .5)
    elif rel == "PREREQUISITE_OF":
        w *= 0.5 + profile.get("global", .5)
    elif rel == "ASSESSED_BY":
        w *= 0.5 + profile.get("active", .5)
    return float(w)


def graph_attention(store, course: str, profile: Dict[str, float], hops: int = 3,
                    restart: float = 0.25, iters: int = 60) -> Dict:
    """Personalised random walk with restart from the course node, over the FSLSM-weighted subgraph.
      attention[node]          = stationary visit probability (sums to 1)  -> 'how much the retriever attends'
      edge_prob[(h,rel,t)]     = P(h -> t): chance the walker leaves h through this edge
      edge_score[(h,rel,t)]    = attention[h] * P(h -> t): how much flow the edge carries (ranks retrieval)
    Forward edges carry weight w, backward 0.5*w, so attention flows down the syllabus but can return."""
    c = _n(course)
    edges = store.neighborhood([course], hops=hops)
    if not edges:
        return {"nodes": [], "attention": {}, "edge_prob": {}, "edge_score": {}, "edges": []}
    names = sorted({c} | {h for h, _, _, _ in edges} | {t for _, _, t, _ in edges})
    idx = {n: i for i, n in enumerate(names)}
    rw = relation_weights_for(profile)
    W = np.zeros((len(names), len(names)))
    for h, r, t, _ in edges:
        w = _edge_weight(r, t, profile, rw)
        W[idx[h], idx[t]] += w
        W[idx[t], idx[h]] += 0.5 * w
    rows = W.sum(1, keepdims=True)
    P = np.divide(W, rows, out=np.zeros_like(W), where=rows > 0)
    e0 = np.zeros(len(names)); e0[idx[c]] = 1.0
    pi = e0.copy()
    for _ in range(iters):
        pi = restart * e0 + (1 - restart) * (pi @ P)
    pi = pi / pi.sum()
    att = {n: float(pi[idx[n]]) for n in names}
    eprob = {(h, r, t): float(P[idx[h], idx[t]]) for h, r, t, _ in edges}
    escore = {k: att[k[0]] * p for k, p in eprob.items()}
    return {"nodes": names, "attention": att, "edge_prob": eprob, "edge_score": escore,
            "edges": [(h, r, t) for h, r, t, _ in edges]}


def retrieve_with_scores(store, course: str, profile: Dict[str, float], hops: int = 2, top_k: int = 15):
    """Top-k facts ranked by flow, with their transition probability. Returns (rows, attention_info)."""
    att = graph_attention(store, course, profile, hops=hops + 1)
    rows = [{"head": h, "rel": r, "tail": t, "prob": att["edge_prob"][(h, r, t)],
             "score": att["edge_score"][(h, r, t)]} for (h, r, t) in att["edges"]]
    # All COVERS edges leave the course with the SAME attention (1 / n_topics), so a plain sort returns the first
    # k topics in syllabus order and the FSLSM profile never changes what is retrieved. Re-rank each edge by the fit
    # of its topic (head or tail) to the profile, using the topic's delivery modes and prerequisite chain.
    try:
        from cognet.causal import match as _m
        struct_aff = profile.get("global", .5) if _m.STRUCT_POLARITY == "global" else 1 - profile.get("global", .5)
    except Exception:
        struct_aff = 1 - profile.get("global", .5)
    topic_set = set(store.topics(course))
    fit_cache = {}

    def fit(node):
        if node not in topic_set:
            return 0.0
        if node not in fit_cache:
            f = topic_flags(store, node)
            fit_cache[node] = (profile.get("visual", .5) * f["visual"] + profile.get("sensing", .5) * f["hands_on"]
                               + struct_aff * f["chain"])
        return fit_cache[node]
    for x in rows:
        x["fit"] = max(fit(x["head"]), fit(x["tail"]))
        x["rank_score"] = x["score"] * (1.0 + x["fit"])
    rows.sort(key=lambda x: -x["rank_score"])
    return rows[:top_k], att


def graph_retrieve(store, course: str, profile: Dict[str, float], hops: int = 2, top_k: int = 15) -> List[str]:
    """FSLSM-aware subgraph retrieval -> plain-text facts for the LLM prompt (ranked by attention flow)."""
    rows, _ = retrieve_with_scores(store, course, profile, hops, top_k)
    return [f"{x['head']} --{x['rel']}--> {x['tail']}" for x in rows]


# ======================================================================= topic helpers (used by the cognitive graph)
def topic_flags(store, topic: str) -> Dict[str, bool]:
    mods = set(store.modalities(topic))
    return {"visual": bool(mods & VISUAL_MODALITIES),
            "hands_on": bool(mods & HANDS_ON_MODALITIES),
            "chain": bool(store.in_prereq_chain(topic))}


def rank_topics(store, course: str, profile: Dict[str, float]) -> List[str]:
    """Order a course's topics by how well they fit the student's FSLSM profile."""
    scored = []
    for t in store.topics(course):
        f = topic_flags(store, t)
        s = (0.1 + profile.get("visual", .5) * f["visual"] + profile.get("sensing", .5) * f["hands_on"]
             + profile.get("global", .5) * f["chain"])
        scored.append((s, t))
    return [t for _, t in sorted(scored, key=lambda x: -x[0])]


def topic_modality_scores(store, topic: str, default=(0.5, 0.5, 0.5)):
    """(visual, practical, structured) strength of ONE topic, from graph evidence; default if unknown."""
    if _n(topic) not in getattr(store, "nodes", {_n(topic): 1}):
        return default
    f = topic_flags(store, topic)
    return (0.8 if f["visual"] else default[0], 0.8 if f["hands_on"] else default[1],
            0.8 if f["chain"] else default[2])


if __name__ == "__main__":
    s = InMemoryGraphStore()
    s.add_triples([
        ("Computer Graphics", "Course", "COVERS", "Rendering", "Topic"),
        ("Computer Graphics", "Course", "COVERS", "Transformations", "Topic"),
        ("Computer Graphics", "Course", "COVERS", "Shaders", "Topic"),
        ("Rendering", "Topic", "DELIVERED_VIA", "visualization", "Modality"),
        ("Shaders", "Topic", "DELIVERED_VIA", "lab", "Modality"),
        ("Transformations", "Topic", "PREREQUISITE_OF", "Rendering", "Topic"),
        ("Computer Graphics", "Course", "ASSESSED_BY", "project", "Assessment"),
        ("Computer Graphics", "Course", "ASSESSED_BY", "final exam", "Assessment"),
    ])
    print(graph_features(s, "Computer Graphics"))
    print(graph_retrieve(s, "Computer Graphics", {"visual": .9, "sensing": .3, "active": .5, "global": .6}))
