"""Cognitive graph construction and attention propagation (SECTION 8), now fed by the course graph."""
import json
import numpy as np
import re
from dataclasses import dataclass, field
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from typing import Dict, List
from cognet.graph.store import rank_topics, topic_modality_scores
from cognet.utils import safe_llm_call


# SECTION 8: REASONING ENGINE
def iterative_reasoning_step(V, E, X, a, profile, course_features, concepts,
                             best_course, step_num, initial_a=None, course_names=None):
    frontier = [n for n in V if a.get(n, 0) > 0.05 and n not in ['Student', 'Context']]
    for node in frontier:
        if node in ['Visual', 'Sensing', 'Active', 'Global']:
            if not any(e[0] == node and e[1] == best_course for e in E):
                E.append((node, best_course, profile.get(node.lower(), 0.5) * 0.5))
        if node == best_course:
            for con in concepts:
                if not any(e[0] == node and e[1] == con for e in E):
                    E.append((node, con, 0.5))
    for n in V:
        if n in X:
            arr = np.array(X[n])
            X[n] = np.clip(arr * 0.9 + 0.1 * arr.mean(), 0, 1).tolist()      # deterministic smoothing (was random noise)
    new_a = {n: 0.01 for n in V}
    for u, v, p in E:
        if v in new_a:
            new_a[v] += p
    if initial_a is not None and course_names is not None:
        alpha = 0.7
        for n in new_a:
            if n in course_names:
                new_a[n] = alpha * initial_a.get(n, 0) + (1 - alpha) * new_a[n]
    total = sum(new_a.values())
    if total > 0:
        for n in new_a:
            new_a[n] /= total
    return V, E, X, new_a, f"  Step {step_num}: Refined attention over {len(frontier)} active nodes."


@dataclass
class CognitiveGraph:
    V: List[str]
    E: List[Dict]
    X: Dict[str, List[float]]
    a: Dict[str, float]
    reasoning_trace: List[str] = field(default_factory=list)
    types: Dict[str, str] = field(default_factory=dict)      # node -> student|context|pole|course|best_course|concept
    best_course: str = None
    student_name: str = None
    country: str = None
    degree: str = None
    semester: str = None
    university: str = None

    def add_reasoning_step(self, step):
        self.reasoning_trace.append(step)


def generate_comparative_cognitive_graph(student_name, profile, courses, course_features,
                                         comparison_results, best_course, country=None,
                                         degree=None, semester=None, university=None,
                                         n_steps=3, llm=None, graph_store=None):
    cg = CognitiveGraph(
        V=[student_name], E=[],
        X={student_name: [profile["visual"], profile["sensing"], profile["active"], profile["global"]]},
        a={student_name: 1.0}, best_course=best_course, student_name=student_name,
        country=country, degree=degree, semester=semester, university=university
    )
    cg.add_reasoning_step("System 1: Expanding context from student profile")
    cg.types[student_name] = "student"
    cg.add_reasoning_step(f"  Profile: V={profile['visual']:.2f}, S={profile['sensing']:.2f}, "
                          f"A={profile['active']:.2f}, G={profile['global']:.2f}")
    ctx_nodes = []
    for v in [country, degree, f"Year: {semester}" if semester else None, university]:
        if v:
            cg.V.append(v)
            cg.X[v] = [0.5]*4
            cg.types[v] = "context"
            cg.a[v] = 0.0
            ctx_nodes.append(v)
    cg.add_reasoning_step(f"  Context: {', '.join(ctx_nodes) if ctx_nodes else 'None'}")
    for c in ctx_nodes:
        cg.E.append({"from": student_name, "to": c, "relation": "has_context",
                     "prob": 0.9, "is_recommended_path": True})
        cg.a[c] = 0.3
    poles = ["Visual", "Sensing", "Active", "Global"]
    ps = {"Visual": profile["visual"], "Sensing": profile["sensing"],
          "Active": profile["active"], "Global": profile["global"]}
    for p in poles:
        cg.V.append(p)
        cg.X[p] = [ps[p], 0, 0, 0]
        cg.types[p] = "pole"
        cg.a[p] = 0.0
        cg.E.append({"from": student_name, "to": p, "relation": "has_preference",
                     "prob": ps[p], "is_recommended_path": True})
        cg.a[p] = ps[p] * 0.3
    for c in courses:
        cg.V.append(c)
        cg.X[c] = [comparison_results[c].get("predicted_grade", 0.5),
                   comparison_results[c].get("ite", 0),
                   course_features[c].get("C_vis", 0.5),
                   course_features[c].get("C_prac", 0.5)]
        cg.a[c] = 0.0
        cg.types[c] = "best_course" if c == best_course else "course"
    for c in courses:
        matches = comparison_results[c].get("matches", {})
        is_best = (c == best_course)
        for ctx in ctx_nodes:
            cg.E.append({"from": ctx, "to": c, "relation": "offers_course",
                         "prob": 0.5, "is_recommended_path": is_best,
                         "ite": comparison_results[c].get("ite", 0)})
            cg.a[c] += 0.05
        for p in poles:
            ep = min(0.95, max(0.05, matches.get(p, 0.0)))
            cg.E.append({"from": p, "to": c, "relation": "matches",
                         "prob": ep, "is_recommended_path": is_best,
                         "ite": comparison_results[c].get("ite", 0)})
            cg.a[c] += ep * 0.1
    cg.add_reasoning_step("System 2: Comparing Impact values")
    for c, d in sorted(comparison_results.items(), key=lambda x: x[1]["ite"], reverse=True):
        cg.add_reasoning_step(f"  {c}: Impact = {d['ite']:.4f}")
    cg.add_reasoning_step(f"  Best course: {best_course} (Impact = {comparison_results[best_course]['ite']:.4f})")

    concepts = []
    _g = []
    if graph_store is not None:
        try:
            _g = rank_topics(graph_store, best_course, profile)[:4]     # topics come from the course graph
        except Exception:
            _g = []
    if len(_g) >= 2:
        concepts = [x.title() for x in _g]
    elif llm is not None:
        try:
            cp = ChatPromptTemplate.from_messages([
                SystemMessage(content="List exactly 4 core topics for this university course. Output ONLY a JSON list of strings."),
                HumanMessage(content=f"Course: {best_course}")
            ])
            cr = safe_llm_call(cp | llm | StrOutputParser(), {})
            cr = re.sub(r'```json\s*', '', cr)
            cr = re.sub(r'```\s*', '', cr)
            concepts = json.loads(cr)
            if not isinstance(concepts, list) or len(concepts) < 2:
                concepts = ["Core Concepts", "Applications", "Implementation", "Advanced Topics"]
        except Exception:
            concepts = ["Core Concepts", "Applications", "Implementation", "Advanced Topics"]
    else:
        concepts = ["Core Concepts", "Applications", "Implementation", "Advanced Topics"]
    if len(concepts) < 4:
        concepts += ["Core Concepts", "Applications", "Implementation", "Advanced Topics"][:4-len(concepts)]
    elif len(concepts) > 4:
        concepts = concepts[:4]

    for con in concepts:
        cg.V.append(con)
        cg.X[con] = [0.0]*4
        cg.a[con] = 0.0
    for con in concepts:
        cl = con.lower()
        vm = 0.8 if any(k in cl for k in
                        ["gate", "circuit", "graphics", "rendering", "animation", "visual"]) else 0.5
        pm = 0.8 if any(k in cl for k in
                        ["process", "memory", "file", "scheduling",
                         "analysis", "refactoring", "testing", "implementation"]) else 0.5
        gm = 0.8 if any(k in cl for k in
                        ["theory", "algorithm", "logic", "design", "architecture", "model"]) else 0.5
        if graph_store is not None:
            vm, pm, gm = topic_modality_scores(graph_store, con, (vm, pm, gm))
        ms = ((1 - abs(profile["visual"] - vm)) + (1 - abs(profile["sensing"] - pm))
              + (1 - abs((1 - profile["global"]) - gm)) + (1 - abs(profile["active"] - 0.5))) / 4.0
        ep = min(0.95, max(0.05, ms))
        cg.E.append({"from": best_course, "to": con, "relation": "teaches_concept",
                     "prob": ep, "is_recommended_path": True})
        cg.a[con] = ep * 0.5
    for con in concepts:
        cg.types[con] = "concept"
    cg.a[student_name] = 0.08
    for c in ctx_nodes:
        cg.a[c] = 0.04
    for p in poles:
        cg.a[p] = ps[p] * 0.04
    cg.a[best_course] = 0.35
    for con in concepts:
        for e in cg.E:
            if e["to"] == con:
                cg.a[con] = e["prob"] * 0.25
                break
    for c in courses:
        if c != best_course:
            cg.a[c] = 0.015
    total = sum(cg.a.values())
    if total > 0:
        for n in cg.V:
            cg.a[n] = cg.a.get(n, 0) / total

    rel_map = {(e["from"], e["to"]): e for e in cg.E}          # remember relation names before propagation
    E_t = [(e["from"], e["to"], e["prob"]) for e in cg.E]
    initial_a = cg.a.copy()
    cnames = list(course_features.keys())
    for s in range(1, n_steps + 1):
        cg.V, E_t, cg.X, cg.a, tr = iterative_reasoning_step(
            cg.V, E_t, cg.X, cg.a, profile, course_features, concepts,
            best_course, s, initial_a=initial_a, course_names=cnames)
        cg.add_reasoning_step(tr)
    cg.E = []
    for u, v, p in E_t:
        base = rel_map.get((u, v), {})
        cg.E.append({"from": u, "to": v, "prob": p,
                     "relation": base.get("relation", "attends" if u in poles else "reasoned"),
                     "is_recommended_path": base.get("is_recommended_path", True),
                     "ite": base.get("ite", 0)})
    total = sum(cg.a.values())
    if total > 0:
        for n in cg.V:
            cg.a[n] = cg.a.get(n, 0) / total
    cg.add_reasoning_step(f"Final attention after {n_steps} iterations: " +
                          ", ".join(f"{n} ({v:.3f})" for n, v in
                                    sorted(cg.a.items(), key=lambda x: x[1], reverse=True)[:8]
                                    if v > 0.01))
    return cg
