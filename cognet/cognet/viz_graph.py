"""
viz_graph.py  --  knowledge-graph style pictures (flat coloured nodes, big readable labels, hub-and-spoke layout,
relation + probability written along the edges, attention value inside the node).

Three pictures, one renderer
  cognitive_spec(...)   Comprehensive Cognitive Graph : Student hub -> context / FSLSM poles -> courses -> concepts
  overlay_spec(...)     Multi-Course Cognitive Overlay: Student hub -> FSLSM poles -> every course (match strength)
  graphrag_spec(...)    Graph RAG                     : course hub -> topics -> modalities, assessments around it

Every spec is drawn by
  render_static(spec, title)  -> matplotlib Figure   (Streamlit st.pyplot and the PDF)
  render_html(spec)           -> vis-network page    (Streamlit components.html; hover for details)

Reading the pictures
  node size / number inside = attention α      edge width = probability p      bold dark edge = recommended / retrieved
"""
import json
import math
import textwrap
from typing import Dict, List, Optional, Tuple

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch

from cognet.graph.store import entity_counts, graph_features, retrieve_with_scores
from cognet.causal.match import style_match

POLES = ["Visual", "Sensing", "Active", "Global"]

# fill, border, legend label  (palette taken from the two reference graphs)
TYPE_STYLE = {
    "student":     ("#124E83", "#0B3558", "Student"),
    "context":     ("#D9C8AE", "#BFA57B", "Context"),
    "pole":        ("#C990C0", "#AF5FA3", "FSLSM pole"),
    "course":      ("#F79767", "#F36924", "Course"),
    "best_course": ("#F16667", "#D12425", "Recommended course"),
    "concept":     ("#FBD134", "#DDAE00", "Concept / topic"),
    "topic":       ("#FBD134", "#DDAE00", "Topic"),
    "modality":    ("#57C7E3", "#1FA8C9", "Modality"),
    "assessment":  ("#8DCC93", "#4FAE5C", "Assessment"),
    "regional":    ("#8DCC93", "#4FAE5C", "Regional course"),
    "international": ("#57C7E3", "#1FA8C9", "International course"),
    "semantic":    ("#FBD134", "#DDAE00", "Semantic estimate"),
}
EDGE_DARK, EDGE_LIGHT, TEXT = "#2F3A45", "#C9CED4", "#1B1F24"
REL_NAME = {"has_preference": "has preference", "has_context": "has context", "offers_course": "offers course",
            "matches": "matches", "attends": "attends", "teaches_concept": "teaches", "reasoned": "reasoned",
            "COVERS": "covers", "DELIVERED_VIA": "delivered via", "PREREQUISITE_OF": "prerequisite of",
            "ASSESSED_BY": "assessed by", "MATCH": "match"}
HIDDEN_RELS = {"offers_course"}                      # constant p=0.50 links: kept in tooltips, hidden in the picture


# ======================================================================= geometry helpers
def polar(r: float, deg: float) -> Tuple[float, float]:
    return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))


def spread_angles(angs: List[float], min_sep: float) -> List[float]:
    """Move ring angles (degrees) the least possible so neighbours are >= min_sep apart; order is preserved.
    Isotonic-regression projection on the unwrapped circle; evenly spaced if the ring is too crowded."""
    n = len(angs)
    if n < 2:
        return list(angs)
    if n * min_sep >= 360:                                   # no room: spread evenly
        start = angs[0]
        return [(start + i * 360.0 / n) % 360 for i in range(n)]
    idx = sorted(range(n), key=lambda i: angs[i] % 360)
    a = [angs[i] % 360 for i in idx]
    gaps = [((a[(k + 1) % n] - a[k]) % 360) for k in range(n)]
    cut = (max(range(n), key=lambda k: gaps[k]) + 1) % n     # start after the largest gap
    order = [(cut + k) % n for k in range(n)]
    u, prev = [], None
    for k in order:                                          # unwrap into an increasing sequence
        v = a[k] if prev is None else a[k] + 360 * (0 if a[k] >= prev else 1)
        while prev is not None and v < prev:
            v += 360
        u.append(v); prev = v
    b = [u[i] - i * min_sep for i in range(n)]               # constraint becomes: b non-decreasing
    blocks = []                                              # pool-adjacent-violators
    for v in b:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s2, c2 = blocks.pop(); blocks[-1][0] += s2; blocks[-1][1] += c2
    fit = []
    for s, c in blocks:
        fit += [s / c] * c
    p = [fit[i] + i * min_sep for i in range(n)]
    if p[-1] + min_sep > p[0] + 360:                         # wrap-around gap too small: shift the cluster centre
        over = p[-1] + min_sep - (p[0] + 360)
        p = [v - over / 2 + (over * i / (n - 1)) * 0 for i, v in enumerate(p)]
        if p[-1] + min_sep > p[0] + 360:
            return [(angs[0] + i * 360.0 / n) % 360 for i in range(n)]
    out = [0.0] * n
    for k, pos_ in zip(order, p):
        out[idx[k]] = pos_ % 360
    return out


def short(label: str, n: int = 30) -> str:
    label = str(label).strip()
    return label if len(label) <= n else label[: n - 1].rstrip() + "…"


def circ_mean(degs: List[float]) -> float:
    x = sum(math.cos(math.radians(d)) for d in degs); y = sum(math.sin(math.radians(d)) for d in degs)
    return math.degrees(math.atan2(y, x)) % 360


# ======================================================================= spec builders
def _node(id_, label, type_, a, sub="", tip="", inside=None, radius=None):
    return {"id": id_, "label": label, "type": type_, "attention": float(a), "sub": sub, "tip": tip or label,
            "inside": inside, "radius": radius}


def cognitive_spec(cg, comparison_results: Dict, profile: Dict[str, float]) -> Dict:
    types = dict(getattr(cg, "types", {}) or {})
    for n in cg.V:
        types.setdefault(n, "student" if n == cg.student_name else "pole" if n in POLES else
                         "best_course" if n == cg.best_course else "course" if n in comparison_results else "concept")
    nodes = []
    for n in cg.V:
        a = float(cg.a.get(n, 0.0)); ty = types[n]
        sub, tip = "", [n, f"type: {ty}", f"attention α = {a:.3f}"]
        if ty in ("course", "best_course"):
            d = comparison_results.get(n, {}); lo, hi = d.get("ite_ci", (0, 0))
            sub = f"impact {d.get('ite', 0):+.3f} · grade {d.get('predicted_grade', 0):.2f}"
            tip += [f"predicted grade {d.get('predicted_grade', 0):.3f}",
                    f"impact {d.get('ite', 0):+.4f} (95% CI {lo:+.3f}..{hi:+.3f})",
                    f"visual/practical/structured = {d.get('C_vis', .5):.2f}/{d.get('C_prac', .5):.2f}/{d.get('C_struct', .5):.2f}",
                    f"credits {d.get('credit_hours', '?')}"]
        elif ty == "pole":
            sub = f"score {profile.get(n.lower(), 0):.2f}"; tip.append(f"profile score {profile.get(n.lower(), 0):.2f}")
        elif ty == "student":
            sub = "V%.2f  S%.2f  A%.2f  G%.2f" % (profile["visual"], profile["sensing"], profile["active"], profile["global"])
        nodes.append(_node(n, n, ty, a, sub, "\n".join(tip), inside="You" if ty == "student" else f"{a:.2f}"))
    edges = []
    for e in cg.E:
        rel, p = e.get("relation", ""), float(e.get("prob", 0)); hi = bool(e.get("is_recommended_path", False))
        show = hi and rel in ("has_preference", "matches", "teaches_concept", "attends")
        edges.append({"from": e["from"], "to": e["to"], "rel": rel, "prob": p, "highlight": hi,
                      "hidden": rel in HIDDEN_RELS, "label": f"{REL_NAME.get(rel, rel)}  p={p:.2f}" if show else "",
                      "tip": f"{e['from']} → {e['to']}\n{rel}\nprobability p = {p:.3f}"})
    # ---- hub-and-spoke layout: wheel around the student, best course east, its concepts fanned out behind it
    pos = {cg.student_name: (0.0, 0.0)}
    ctx = [n for n in cg.V if types[n] == "context"]; poles = [n for n in cg.V if types[n] == "pole"]
    courses = [n for n in cg.V if types[n] in ("course", "best_course")]; concepts = [n for n in cg.V if types[n] == "concept"]
    for i, n in enumerate(ctx):
        pos[n] = polar(5.6, 90 - i * 360 / max(1, len(ctx)))
    for i, n in enumerate(poles):
        pos[n] = polar(10.0, 135 - i * 360 / max(1, len(poles)))
    best = cg.best_course if cg.best_course in courses else (courses[0] if courses else None)
    others = [c for c in courses if c != best]
    if best:
        pos[best] = polar(18.5, 0)
    for k, c in enumerate(others):
        pos[c] = polar(18.5, 360 * (k + 1) / (len(others) + 1))
    if best and concepts:
        span = min(140, 42 * max(1, len(concepts) - 1))
        for k, c in enumerate(concepts):
            ang = 0 if len(concepts) == 1 else -span / 2 + span * k / (len(concepts) - 1)
            bx, by = pos[best]; dx, dy = polar(7.4, ang); pos[c] = (bx + dx, by + dy)
    for n in nodes:                                           # labels of context satellites point away from the student
        if n["type"] == "context" and n["id"] in pos:
            x, y = pos[n["id"]]
            n["labelpos"] = ("above" if y > 0 else "below") if abs(y) >= abs(x) else ("right" if x > 0 else "left")
    rank = sorted([(n["label"], n["attention"], n["type"], "") for n in nodes], key=lambda x: -x[1])[:9]
    trace = [s.strip() for s in cg.reasoning_trace if "Final attention" not in s][-5:]
    return {"nodes": nodes, "edges": edges, "pos": pos,
            "legend_types": ["student", "context", "pole", "course", "best_course", "concept"],
            "panels": [{"kind": "bars", "title": "Attention after propagation (α)", "items": rank},
                       {"kind": "text", "title": "Reasoning trace", "lines": trace}]}


def overlay_spec(profile: Dict[str, float], course_features: Dict, comparison_results: Dict,
                 student_name: str, best_course: Optional[str] = None) -> Dict:
    """Multi-Course Cognitive Overlay: how strongly each FSLSM pole matches each course."""
    nodes = [_node(student_name, student_name, "student", 0.2, "", inside="You", radius=1.1)]
    for p in POLES:
        s = profile[p.lower()]
        nodes.append(_node(p, p, "pole", s, f"score {s:.2f}", f"{p} score {s:.2f}", inside=f"{s:.2f}", radius=0.62 + 0.45 * s))
    fits = {c: style_match(profile, f)["overall"] for c, f in course_features.items()}
    fmax = max(fits.values()) if fits else 1
    edges = [{"from": student_name, "to": p, "rel": "has_preference", "prob": profile[p.lower()], "highlight": True,
              "hidden": False, "label": f"{profile[p.lower()]:.2f}", "tip": f"{p} score {profile[p.lower()]:.2f}"} for p in POLES]
    for c, f in course_features.items():
        d = comparison_results.get(c, {}); st_ = d.get("source_type", "semantic"); lo, hi = d.get("ite_ci", (0, 0))
        st_ = st_ if st_ in ("regional", "international", "semantic") else "semantic"
        crs = _node(c, c, st_, fits[c], f"impact {d.get('ite', 0):+.3f} · credits {d.get('credit_hours', '?')}",
                    "\n".join([c, f"source: {d.get('source_label', st_)}", f"match strength {fits[c]:.3f}",
                               f"predicted grade {d.get('predicted_grade', 0):.3f}",
                               f"impact {d.get('ite', 0):+.4f} (95% CI {lo:+.3f}..{hi:+.3f})"]),
                    inside=f"{d.get('predicted_grade', 0):.2f}", radius=0.85 + 0.55 * (fits[c] / fmax))
        crs["recommended"] = (c == best_course)
        nodes.append(crs)
        for p in POLES:
            m = style_match(profile, f)[p]
            edges.append({"from": p, "to": c, "rel": "MATCH", "prob": m, "highlight": c == best_course,
                          "hidden": False, "label": f"{m:.2f}", "course_color": st_,
                          "tip": f"{p} ↔ {c}\nstyle match = 1 − |student − course| = {m:.3f}"})
    pos = {student_name: (0.0, 0.0)}
    for i, p in enumerate(POLES):
        pos[p] = polar(8.0, 135 - i * 90)
    cl = list(course_features)
    for i, c in enumerate(cl):
        pos[c] = polar(16.0, 90 - i * 360 / max(1, len(cl)) + (20 if len(cl) > 1 else 0))
    forest = [(c, comparison_results.get(c, {}).get("ite", 0), *comparison_results.get(c, {}).get("ite_ci", (0, 0)),
               c == best_course) for c in cl]
    basis = (comparison_results.get(best_course, {}) or {}).get("basis", "")
    note = {"causal": "Paired test separates the courses: ranked on expected grade.",
            "fslsm_fit": "Impacts not separated (paired test): ranked on learning-style fit.",
            "model_tied": "Top impacts not clearly separated: highest personalised estimate shown; alternatives are tied.",
            "single": "One course entered: no comparison.",
            "evidence_only": "Courses without course-content evidence were not eligible."}.get(basis, "")
    return {"nodes": nodes, "edges": edges, "pos": pos,
            "legend_types": ["student", "pole", "regional", "international", "semantic"],
            "panels": [{"kind": "forest", "title": "Estimated grade impact vs average course (95% CI)", "items": forest},
                       {"kind": "text", "title": "How to read", "lines": [
                           "Number in a course = predicted grade.", "Course size = learning-style match strength.",
                           "Edge label = style match 1 − |student − course|.", "Red ring (★) = recommended course.", note]}]}


def graphrag_spec(store, course: str, profile: Dict[str, float], top_k: int = 12, hops: int = 2) -> Optional[Dict]:
    rows, att = retrieve_with_scores(store, course, profile, hops=hops, top_k=top_k)
    if not att["edges"]:
        return None
    c = course.strip().lower(); a = att["attention"]; feats = graph_features(store, course)
    retrieved = {(r["head"], r["rel"], r["tail"]) for r in rows}
    labelled = {(r["head"], r["rel"], r["tail"]) for r in rows[:7]} | \
               {(r["head"], r["rel"], r["tail"]) for r in rows if r["prob"] >= 0.4}
    all_topics = list(store.topics(course))
    for h, r, t in att["edges"]:
        if r in ("COVERS", "PREREQUISITE_OF"):
            for n in (h, t):
                if n != c and n not in all_topics:
                    all_topics.append(n)
    MAX_T = 9                                                 # keep the picture readable: show the 9 most-attended topics
    topics = sorted(all_topics, key=lambda x: -a.get(x, 0))[:MAX_T]
    hidden_topics = len(all_topics) - len(topics)
    shown = set(topics) | {c}
    vis_edges = [(h, r, t) for h, r, t in att["edges"]
                 if r != "SCHEDULED_IN" and (r in ("COVERS", "PREREQUISITE_OF") and h in shown and t in shown
                                             or r == "DELIVERED_VIA" and h in shown or r == "ASSESSED_BY")]
    mods, assess = [], []
    for h, r, t in vis_edges:
        if r == "DELIVERED_VIA" and t not in mods: mods.append(t)
        if r == "ASSESSED_BY" and t not in assess: assess.append(t)
    amax = max(a.values()) or 1
    nodes = [_node(c, course, "best_course", a.get(c, 0), "", f"{course}\nattention α = {a.get(c, 0):.3f}",
                   inside=f"{a.get(c, 0):.2f}", radius=1.4)]
    for n, ty in [(t, "topic") for t in topics] + [(m, "modality") for m in mods] + [(x, "assessment") for x in assess]:
        nodes.append(_node(n, n, ty, a.get(n, 0), "", f"{n}\ntype: {ty}\nattention α = {a.get(n, 0):.3f}",
                           inside=f"{a.get(n, 0):.2f}", radius=(0.52 if ty != "topic" else 0.62) + 0.5 * math.sqrt(a.get(n, 0) / amax)))
    edges = []
    for h, r, t in vis_edges:
        key = (h, r, t); p = att["edge_prob"][key]; hi = key in retrieved
        edges.append({"from": h, "to": t, "rel": r, "prob": p, "highlight": hi, "hidden": False,
                      "label": f"{REL_NAME.get(r, r)}  p={p:.2f}" if key in labelled else "",
                      "tip": f"{h} → {t}\n{r}\ntransition probability p = {p:.3f}\nflow α·p = {att['edge_score'][key]:.4f}"
                             + (f"\nRETRIEVED (top {top_k})" if hi else "")})
    # ---- layout: course hub, topics ring, assessments inner, modalities outer next to their topics
    pos = {c: (0.0, 0.0)}; n_t = max(1, len(topics)); tang = {}; r_top = max(9.4, 1.35 * n_t)
    for i, t in enumerate(topics):
        r_top = max(9.4, 1.35 * n_t)
        tang[t] = (90 - i * 360 / n_t) % 360; pos[t] = polar(r_top, tang[t])
    if assess:
        bis = sorted([(90 - (i + .5) * 360 / n_t) % 360 for i in range(n_t)], key=lambda d: abs(((d + 90) % 360) - 180))
        for k, x in enumerate(assess):
            pos[x] = polar(6.0, bis[k] if k < len(bis) else 270 + 25 * k)
    parents = {m: [tang[h] for h, r, t in vis_edges if r == "DELIVERED_VIA" and t == m and h in tang] for m in mods}
    base = [circ_mean(parents[m]) if parents[m] else 0.0 for m in mods]
    for m, ang in zip(mods, spread_angles(base, 24.0)):
        pos[m] = polar(max(9.4, 1.35 * n_t) + 5.8, ang)
    ev = feats.get("evidence", {})
    feat_items = [(k, feats.get(k) or 0.0, "modality", short(", ".join(ev.get(k, [])[:2]), 34) or "no evidence topics")
                  for k in ("C_vis", "C_prac", "C_struct")]
    facts = [f"{i + 1}. {short(r['head'], 14)} –{REL_NAME.get(r['rel'], r['rel'])}→ {short(r['tail'], 26)}  p={r['prob']:.2f}"
             for i, r in enumerate(rows)]
    cnt = entity_counts(store, course)
    ent = [(k, float(v), {"Topic": "topic", "Modality": "modality", "Assessment": "assessment", "Course": "best_course"}.get(k, "pole"), "")
           for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])]
    return {"nodes": nodes, "edges": edges, "pos": pos, "legend_types": ["best_course", "topic", "modality", "assessment"],
            "panels": [{"kind": "bars", "title": f"Entities in the course graph  ({len(att['edges'])} triples)", "items": ent, "fmt": "{:.0f}"},
                       {"kind": "bars", "title": "Query: FSLSM profile (re-weights edges)",
                        "items": [(p, profile[p.lower()], "pole", "") for p in POLES], "max": 1.0},
                       {"kind": "bars", "title": "Features computed from the graph", "items": feat_items, "max": 1.0},
                       {"kind": "text", "title": f"Retrieved triples (top {len(rows)})", "lines": facts}]}


# ======================================================================= static renderer
RS = 1.6                                                   # global node-size scale (big, readable nodes like the references)


def _radius(n: Dict, amax: float) -> float:
    if n.get("radius"):
        return n["radius"] * RS
    if n["type"] == "student":
        return 1.1 * RS
    base = 0.5 + 0.55 * math.sqrt(max(n["attention"], 0.0) / amax) if amax > 0 else 0.5
    return base * (0.85 if n["type"] == "context" else 1.0) * RS


def _stroke(w=3.0):
    return [pe.withStroke(linewidth=w, foreground="white")]


def render_static(spec: Dict, title: str, pdf_mode: bool = False):
    pos = spec["pos"]
    nodes = {n["id"]: n for n in spec["nodes"] if n["id"] in pos}
    amax = max([n["attention"] for n in nodes.values() if n["type"] != "student"] + [1e-9])
    fs = 0.92 if pdf_mode else 1.0
    n_pan = len(spec["panels"])
    fig = plt.figure(figsize=(14, 9.2) if pdf_mode else (18, 11.2))
    gs = GridSpec(n_pan, 2, width_ratios=[3.5, 1.35], wspace=0.07, hspace=0.55, figure=fig)
    ax = fig.add_subplot(gs[:, 0])
    ax.set_aspect("equal", adjustable="datalim"); ax.axis("off")
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 4.2, max(xs) + 4.2); ax.set_ylim(min(ys) - 4.4, max(ys) + 3.2)
    patches = {}
    for nid, n in nodes.items():
        fill, border, _ = TYPE_STYLE.get(n["type"], ("#999", "#666", ""))
        r = _radius(n, amax)
        c = Circle(pos[nid], r, facecolor=fill, edgecolor=border, linewidth=1.5, zorder=3)
        ax.add_patch(c); patches[nid] = c
        if n.get("recommended"):                                  # red ring marks the recommended course (overlay)
            ax.add_patch(Circle(pos[nid], r + 0.28, fill=False, edgecolor="#D12425", linewidth=2.0, zorder=2.5))

    for e in sorted(spec["edges"], key=lambda e: e["highlight"]):
        if e.get("hidden") or e["from"] not in patches or e["to"] not in patches:
            continue
        x1, y1 = pos[e["from"]]; x2, y2 = pos[e["to"]]
        p = max(0.0, min(1.0, e["prob"])); hi = e["highlight"]
        if e["rel"] == "MATCH" and e.get("course_color"):          # overlay: edge takes the course's source colour
            color = TYPE_STYLE[e["course_color"]][1] if hi else TYPE_STYLE[e["course_color"]][0]
        else:
            color = EDGE_DARK if hi else "#7B8794"
        lw = (0.8 + 0.9 * p) if hi else (0.6 + 0.3 * p)      # thin solid = recommended/retrieved, thin dashed = other
        rad = 0.07
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), patchA=patches[e["from"]], patchB=patches[e["to"]],
                                     arrowstyle="-|>", mutation_scale=12 if hi else 8, lw=lw, color=color,
                                     alpha=0.95 if hi else 0.8, linestyle="-" if hi else (0, (3, 2.5)), connectionstyle=f"arc3,rad={rad}", zorder=2 if hi else 1))
        if e["label"] and (hi or e.get("rel") in ("MATCH", "has_preference")):   # label only the edges that carry the story
            dx, dy = x2 - x1, y2 - y1
            lab = e["label"]
            if "  p=" in lab and math.hypot(dx, dy) < 12.5:      # short edge: keep only the probability
                lab = lab.split("  ")[-1]
            cx, cy = (x1 + x2) / 2 + rad * dy, (y1 + y2) / 2 - rad * dx
            t = 0.64 if e.get("rel") in ("has_preference", "has_context") else 0.5
            mx = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t ** 2 * x2
            my = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t ** 2 * y2
            ang = math.degrees(math.atan2(dy, dx))
            if ang > 90 or ang < -90:
                ang += 180
            ax.text(mx, my, lab, fontsize=9.2 * fs, color="#4A5560", ha="center", va="center", rotation=ang,
                    rotation_mode="anchor", zorder=6, path_effects=_stroke(2.4))

    for nid, n in nodes.items():
        x, y = pos[nid]; r = patches[nid].get_radius()
        if n.get("inside"):
            ax.text(x, y, n["inside"], ha="center", va="center", fontsize=(10.5 if n["type"] == "student" else 9.4) * fs,
                    fontweight="bold", color="white" if n["type"] in ("student", "best_course", "course") else TEXT, zorder=7)
        lp = n.get("labelpos", "below")
        name = "\n".join(textwrap.wrap(short(n["label"], 34), 14 if lp in ("left", "right") else 20)) or n["label"]
        txt = name + (("\n" + n["sub"]) if n["sub"] else "")
        if lp == "below":
            ax.text(x, y - r - 0.22, name, ha="center", va="top", fontsize=12.2 * fs, fontweight="bold" if n.get("recommended") or n["type"] in ("best_course", "student") else "normal",
                    color=TEXT, zorder=8, path_effects=_stroke(2.6))
            if n["sub"]:
                ax.text(x, y - r - 0.22 - 0.80 * (name.count("\n") + 1) - 0.12, n["sub"], ha="center", va="top",
                        fontsize=9.4 * fs, color="#5A6570", zorder=8, path_effects=_stroke(2.4))
        else:                                                   # beside / above: name + sub as one block
            ox, oy, ha, va = {"above": (0, r + 0.25, "center", "bottom"), "right": (r + 0.3, 0, "left", "center"),
                              "left": (-(r + 0.3), 0, "right", "center")}[lp]
            ax.text(x + ox, y + oy, name, ha=ha, va=va, fontsize=12.2 * fs,
                    fontweight="bold" if n.get("recommended") or n["type"] in ("best_course", "student") else "normal", color=TEXT,
                    zorder=8, path_effects=_stroke(2.6), multialignment=ha if ha != "center" else "center")
    handles = []
    for t in spec["legend_types"]:
        fill, border, lab = TYPE_STYLE[t]
        handles.append(plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=fill, markeredgecolor=border,
                                  markeredgewidth=2, markersize=14, label=lab))
    handles.append(plt.Line2D([0], [0], color=EDGE_DARK, lw=1.6, label="recommended / retrieved"))
    handles.append(plt.Line2D([0], [0], color="#7B8794", lw=1.2, ls="--", label="other"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4 if not pdf_mode else 3,
              fontsize=11 * fs, frameon=False, handletextpad=0.5, columnspacing=1.6)
    ax.text(0.0, 1.0, "number in node = attention α   ·   edge width / label = probability p", transform=ax.transAxes,
            fontsize=11 * fs, color="#4A5560", va="bottom", ha="left")
    ax.set_title(title, fontsize=19 * fs, fontweight="bold", loc="left", color=TEXT, pad=26 * fs)

    for i, pan in enumerate(spec["panels"]):
        pa = fig.add_subplot(gs[i, 1])
        pa.set_title(pan["title"], fontsize=12.2 * fs, fontweight="bold", loc="left", color=TEXT)
        if pan["kind"] == "bars":
            items = pan["items"][::-1]
            labs = [it[0][:26] for it in items]; vals = [it[1] for it in items]
            cols = [TYPE_STYLE.get(it[2], ("#999", "#666", ""))[0] for it in items]
            bds = [TYPE_STYLE.get(it[2], ("#999", "#666", ""))[1] for it in items]
            pa.barh(labs, vals, color=cols, edgecolor=bds, linewidth=1.4, height=0.68)
            vmax = pan.get("max") or max(vals + [1e-9])
            pa.set_xlim(0, vmax * 1.55 if not pan.get("max") else 1.9)
            if "fmt" in pan: pa.set_xlim(0, vmax * 1.3)
            for j, (v, it) in enumerate(zip(vals, items)):
                pa.text(v, j, "  " + pan.get("fmt", "{:.3f}").format(v) + (f"   {it[3]}" if it[3] else ""), va="center", fontsize=9.4 * fs, color=TEXT)
            pa.tick_params(labelsize=10.2 * fs, length=0); pa.set_xticks([])
            for s in ("top", "right", "bottom"):
                pa.spines[s].set_visible(False)
        elif pan["kind"] == "forest":
            items = pan["items"][::-1]
            for j, (cn, m, lo, hi, best) in enumerate(items):
                col = "#D12425" if best else "#2F3A45"
                pa.plot([lo, hi], [j, j], color=col, lw=3.2, solid_capstyle="round"); pa.plot([m], [j], "o", color=col, ms=9)
                pa.text(0.0, j + 0.32, ("★ " if best else "") + cn[:26], transform=pa.get_yaxis_transform(),
                        fontsize=10 * fs, color=col, va="bottom", ha="left")
            pa.axvline(0, color="#8A94A0", lw=1.2, ls="--"); pa.set_yticks([]); pa.set_ylim(-0.6, len(items) - 0.15)
            pa.tick_params(labelsize=9.5 * fs)
            from matplotlib.ticker import FormatStrFormatter, MaxNLocator
            pa.xaxis.set_major_locator(MaxNLocator(4)); pa.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            for s in ("top", "right", "left"):
                pa.spines[s].set_visible(False)
        else:
            pa.axis("off")
            fig.canvas.draw()
            h_in = max(pa.get_window_extent().height / fig.dpi, 0.5)
            fsz = 9.6 * fs
            step = fsz * 1.45 / 72 / h_in
            y = 0.96
            for line in pan["lines"]:
                if not line:
                    continue
                wrapped = textwrap.wrap(line, 70, subsequent_indent="      ") or [""]
                if y - step * len(wrapped) < -0.02:
                    break
                pa.text(0.0, y, "\n".join(wrapped), fontsize=fsz, va="top", color=TEXT, transform=pa.transAxes, linespacing=1.3)
                y -= step * len(wrapped) + step * 0.25
    return fig


# ======================================================================= interactive renderer (vis-network)
def render_html(spec: Dict, height: int = 720) -> str:
    pos = spec["pos"]; S = 34
    nodes = [n for n in spec["nodes"] if n["id"] in pos]
    amax = max([n["attention"] for n in nodes if n["type"] != "student"] + [1e-9])
    vn, ve = [], []
    for n in nodes:
        fill, border, _ = TYPE_STYLE.get(n["type"], ("#999", "#666", ""))
        r = _radius(n, amax)
        lab = n["label"] + (("\n" + n["sub"]) if n["sub"] else "")
        vn.append({"id": n["id"], "label": lab, "title": n["tip"], "shape": "dot", "size": r * 22,
                   "color": {"background": fill, "border": border}, "borderWidth": 3, "borderWidthSelected": 5,
                   "x": pos[n["id"]][0] * S, "y": -pos[n["id"]][1] * S,
                   "font": {"size": 15, "color": TEXT, "face": "Arial", "strokeWidth": 4, "strokeColor": "#ffffff"}})
    for e in spec["edges"]:
        if e.get("hidden") or e["from"] not in pos or e["to"] not in pos:
            continue
        hi = e["highlight"]
        if e["rel"] == "MATCH" and e.get("course_color"):
            col = TYPE_STYLE[e["course_color"]][1] if hi else TYPE_STYLE[e["course_color"]][0]
        else:
            col = EDGE_DARK if hi else EDGE_LIGHT
        ve.append({"from": e["from"], "to": e["to"], "arrows": "to", "title": e["tip"], "label": e["label"],
                   "width": (1.6 + 5 * e["prob"]) if hi else (0.8 + 1.4 * e["prob"]),
                   "color": {"color": col, "opacity": 0.95 if hi else 0.7},
                   "font": {"size": 12, "align": "middle", "color": "#3C4650", "strokeWidth": 4, "strokeColor": "#ffffff"},
                   "smooth": {"type": "curvedCW", "roundness": 0.07}})
    legend = "".join(f'<span style="display:inline-flex;align-items:center;margin-right:16px"><i style="width:13px;height:13px;'
                     f'border-radius:50%;background:{TYPE_STYLE[t][0]};border:2px solid {TYPE_STYLE[t][1]};display:inline-block;'
                     f'margin-right:6px"></i>{TYPE_STYLE[t][2]}</span>' for t in spec["legend_types"])
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<script src="https://cdnjs.cloudflare.com/ajax/libs/vis-network/9.1.9/vis-network.min.js"></script>
<style>body{{margin:0;font-family:Arial,sans-serif}} #g{{width:100%;height:{height}px;border:1px solid #e1e4e8;border-radius:10px}}
#l{{font-size:13px;padding:6px 2px 8px;color:#333}}</style></head><body>
<div id="l">{legend}<br><small>node size = attention α · edge width / label = probability p · dark edges = recommended / retrieved · hover for details · drag to rearrange</small></div>
<div id="g"></div>
<script>
var nodes = new vis.DataSet({json.dumps(vn)});
var edges = new vis.DataSet({json.dumps(ve)});
new vis.Network(document.getElementById('g'), {{nodes: nodes, edges: edges}},
  {{physics:{{enabled:false}}, interaction:{{hover:true, tooltipDelay:80, dragNodes:true, zoomView:true}}, nodes:{{shadow:false}}}});
</script></body></html>"""


# ======================================================================= convenience entry points
def draw_cognitive_graph(cg, comparison_results, profile, title="Comprehensive Cognitive Graph", pdf_mode=False):
    return render_static(cognitive_spec(cg, comparison_results, profile), title, pdf_mode)


def draw_multi_course_overlay(profile, course_features, comparison_results, student_name, best_course=None,
                              title=None, pdf_mode=False):
    spec = overlay_spec(profile, course_features, comparison_results, student_name, best_course)
    return render_static(spec, title or f"Multi-Course Cognitive Overlay: {student_name}", pdf_mode)


def draw_graphrag(store, course, profile, title=None, top_k=12, pdf_mode=False):
    spec = graphrag_spec(store, course, profile, top_k=top_k)
    if spec is None:
        return None
    return render_static(spec, title or f"Graph RAG: {course}", pdf_mode)
