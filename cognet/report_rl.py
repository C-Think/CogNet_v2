"""PDF report built with ReportLab (flowing layout).

Why: the matplotlib report placed every table at fixed page coordinates, so long tables were cut at 30 rows,
text was centred, and nothing could flow onto the next page. Here every section flows, tables are left-aligned with
wrapped cells and a repeating header row, and pages are numbered "Page X of Y".

Sections
  1  Student, learning-style profile, recommendation, logical breakdown, evidence summary
  2  Learning-style match and comparison of ALL courses (features, impact, 95% CI, tie status)
  3  Sources and learning resources
  4  Figures: multi-course overlay, cognitive graph
  5  Graph RAG, for EVERY course with a graph: features + evidence topics, entity counts, graph figure,
     the facts retrieved for the LLM, and the COMPLETE triple table
  6  Retrieval log (the RAG pipeline's log, colour-coded)
  7  Reasoning trace
  8  Master causal explanation
"""
import os
import re
from io import BytesIO
from typing import Dict, List, Optional
from xml.sax.saxutils import escape

import matplotlib
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

import cognet.causal.match as _match
from cognet.causal.match import style_match
from cognet.sources import describe_source, get_learning_resources_with_urls

# ------------------------------------------------------------------ fonts (DejaVu ships with matplotlib: has → α ★ ≥)
_FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
try:
    pdfmetrics.registerFont(TTFont("DV", os.path.join(_FONT_DIR, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DV-B", os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DV-M", os.path.join(_FONT_DIR, "DejaVuSansMono.ttf")))
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV", boldItalic="DV-B")
    F, FB, FM = "DV", "DV-B", "DV-M"
except Exception:                                    # fall back to built-ins
    F, FB, FM = "Helvetica", "Helvetica-Bold", "Courier"

INK, MUTED, RULE = colors.HexColor("#1F2933"), colors.HexColor("#5F6B76"), colors.HexColor("#D5D9DE")
HEAD_BG, ZEBRA, ACCENT = colors.HexColor("#2F3A45"), colors.HexColor("#F3F5F7"), colors.HexColor("#1565C0")
GOOD, BAD, HILITE = colors.HexColor("#2E7D32"), colors.HexColor("#C62828"), colors.HexColor("#FFF4D6")

S = {
    "title": ParagraphStyle("title", fontName=FB, fontSize=18, leading=22, textColor=INK, spaceAfter=2),
    "subtitle": ParagraphStyle("subtitle", fontName=F, fontSize=10.5, leading=14, textColor=MUTED, spaceAfter=10),
    "h1": ParagraphStyle("h1", fontName=FB, fontSize=13.5, leading=17, textColor=INK, spaceBefore=10, spaceAfter=6,
                         keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName=FB, fontSize=11, leading=14, textColor=ACCENT, spaceBefore=8, spaceAfter=4,
                         keepWithNext=1),
    "body": ParagraphStyle("body", fontName=F, fontSize=9.5, leading=13.5, textColor=INK, alignment=TA_LEFT,
                           spaceAfter=4),
    "note": ParagraphStyle("note", fontName=F, fontSize=8, leading=10.5, textColor=MUTED, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName=F, fontSize=8, leading=10, textColor=INK, alignment=TA_LEFT),
    "cellb": ParagraphStyle("cellb", fontName=FB, fontSize=8, leading=10, textColor=colors.white, alignment=TA_LEFT),
    "mono": ParagraphStyle("mono", fontName=FM, fontSize=7, leading=9, textColor=INK, alignment=TA_LEFT),
    "expl": ParagraphStyle("expl", fontName=F, fontSize=10.5, leading=16, textColor=INK, alignment=TA_LEFT,
                           spaceAfter=8),
}

PAGE_W, PAGE_H = A4
MARGIN = 1.7 * cm
FRAME_W = PAGE_W - 2 * MARGIN


def _p(text, style="cell"):
    """Paragraph with XML escaping; long unbroken tokens (URLs) get break opportunities."""
    t = escape(str(text if text is not None else ""))
    return Paragraph(t, S[style])          # ReportLab splits long words / URLs by itself


def _table(headers, rows, widths, highlight_rows=(), font_size=None, mono=False):
    """Left-aligned, wrapped, zebra-striped table whose header repeats on every page."""
    st_cell = "mono" if mono else "cell"
    data = [[_p(h, "cellb") for h in headers]] + [[c if hasattr(c, "wrap") else _p(c, st_cell) for c in r] for r in rows]
    tw = [w * FRAME_W for w in widths]
    t = Table(data, colWidths=tw, repeatRows=1, hAlign="LEFT")
    style = [("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("ALIGN", (0, 0), (-1, -1), "LEFT"),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
             ("BOX", (0, 0), (-1, -1), 0.6, RULE),
             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for i in range(1, len(data)):
        if i in highlight_rows:
            style.append(("BACKGROUND", (0, i), (-1, i), HILITE))
        elif i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
    t.setStyle(TableStyle(style))
    return t


def _kv(rows, widths=(0.42, 0.58)):
    """Two-column attribute / value table (no dark header)."""
    data = [[_p(k, "cell"), v if hasattr(v, "wrap") else _p(v, "cell")] for k, v in rows]
    t = Table(data, colWidths=[w * FRAME_W for w in widths], hAlign="LEFT")
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "LEFT"),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE), ("BOX", (0, 0), (-1, -1), 0.6, RULE),
             ("BACKGROUND", (0, 0), (0, -1), ZEBRA),
             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for i in range(len(data)):
        style.append(("FONTNAME", (0, i), (0, i), FB))
    t.setStyle(TableStyle(style))
    return t


def _fig_image(fig, max_w=FRAME_W, max_h=PAGE_H - 2 * MARGIN - 3 * cm):
    """matplotlib figure -> ReportLab Image scaled to fit the frame (aspect preserved)."""
    if fig is None:
        return None
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image(buf)
    iw, ih = img.imageWidth, img.imageHeight
    scale = min(max_w / iw, max_h / ih)
    img.drawWidth, img.drawHeight = iw * scale, ih * scale
    img.hAlign = "LEFT"
    return img


class _NumberedCanvas(rl_canvas.Canvas):
    """Adds 'Page X of Y' and a running footer after the whole document is laid out."""
    footer_left = "CogNet Advisor Report"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._saved = []

    def showPage(self):
        self._saved.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        n = len(self._saved)
        for st in self._saved:
            self.__dict__.update(st)
            self.setStrokeColor(RULE)
            self.setLineWidth(0.5)
            self.line(MARGIN, 1.2 * cm, PAGE_W - MARGIN, 1.2 * cm)
            self.setFont(F, 7.5)
            self.setFillColor(MUTED)
            self.drawString(MARGIN, 0.8 * cm, self.footer_left)
            self.drawRightString(PAGE_W - MARGIN, 0.8 * cm, f"Page {self._pageNumber} of {n}")
            super().showPage()
        super().save()


def _log_colour(line: str) -> str:
    l = line.lower()
    if "success" in l or "hybrid rag ok" in l:
        return "#2E7D32"
    if any(w in l for w in ("rejected", "failed", "not usable", "error", "skipped", "no university-domain")):
        return "#C62828"
    if any(w in l for w in ("curated", "drafted", "semantic", "fallback", "llm_outline", "typical outline")):
        return "#B26A00"
    if line.startswith("---"):
        return "#1565C0"
    return "#1F2933"


# ====================================================================================== main entry
def generate_pdf_report(profile, comparison_results, explanation, cg, simple_fig,
                        student_name, country, degree, semester, university,
                        courses, course_features, logo_path=None, graph_store=None,
                        retrieval_log: Optional[List[str]] = None, triples_top_k: int = 12):
    from cognet.graph.store import entity_counts, graph_features, triples_table
    from cognet.viz_graph import draw_cognitive_graph, draw_graphrag, draw_multi_course_overlay

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN,
                            bottomMargin=1.8 * cm, title=f"CogNet Advisor Report - {student_name}",
                            author="CogNet Advisor")
    story = []
    best = cg.best_course
    d = comparison_results[best]

    # ------------------------------------------------------------- 1. header + profile + recommendation
    head = [Paragraph("CogNet Advisor Report", S["title"]),
            Paragraph("Cognitive Graph-Based Personalized Course Recommendation using FSLSM", S["subtitle"])]
    if logo_path and os.path.exists(logo_path):
        try:
            logo = Image(logo_path, width=1.8 * cm, height=1.8 * cm)
            t = Table([[logo, head]], colWidths=[2.2 * cm, FRAME_W - 2.2 * cm], hAlign="LEFT")
            t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
            story.append(t)
        except Exception:
            story += head
    else:
        story += head
    story.append(_kv([("Student", student_name), ("Country", country), ("Degree", degree), ("Year of study", semester),
                      ("University", university or "N/A"), ("Courses compared", ", ".join(courses))]))

    story.append(Paragraph("Learning-style profile (FSLSM)", S["h1"]))
    pairs = [("Visual", "Verbal", "visual"), ("Sensing", "Intuitive", "sensing"),
             ("Active", "Reflective", "active"), ("Global", "Sequential", "global")]
    prof_rows = []
    for a, b, k in pairs:
        v = float(profile[k])
        dom = a if v > 0.5 else b if v < 0.5 else "balanced"
        prof_rows.append([f"{a} / {b}", f"{v:.3f}", f"{1 - v:.3f}", dom])
    story.append(_table(["Scale", "First pole", "Second pole", "Leaning"], prof_rows, [0.34, 0.2, 0.2, 0.26]))

    story.append(Paragraph("Recommended course", S["h1"]))
    iv = float(d.get("ite", 0.0))
    basis_txt = {"causal": "Expected grade: paired test separates the top courses",
                 "model_tied": "Highest personalised estimate; top courses statistically tied",
                 "fslsm_fit": "Learning-style fit among statistically tied courses",
                 "single": "Only one course entered",
                 "evidence_only": "Only course with usable content evidence"}.get(d.get("basis", ""), d.get("basis", ""))
    rec = [("Course", best), ("Predicted grade impact", f"{iv:+.4f} ({iv * 100:+.2f}%)"),
           ("Final predicted grade", f"{d.get('predicted_grade', 0):.3f}"),
           ("Recommendation basis", basis_txt),
           ("Credit hours", d.get("credit_hours", "Unknown")), ("Source", d.get("source_label", ""))]
    ns = d.get("n_splits")
    if d.get("rscore") is not None:
        lo_, hi_ = d.get("rscore_range") or (d["rscore"], d["rscore"])
        head = f"{d['rscore_fixed']:+.4f} (fixed split); " if d.get("rscore_fixed") is not None else ""
        rec.append(("Held-out R-score (course effects)", head +
                    (f"mean of {ns} splits {d['rscore']:+.4f}, range {lo_:+.4f} to {hi_:+.4f}" if ns
                     else f"{d['rscore']:+.4f}")))
    if d.get("r2_outcome") is not None:
        lo_, hi_ = d.get("r2_range") or (d["r2_outcome"], d["r2_outcome"])
        head = f"{d['r2_fixed']:.1%} (fixed split); " if d.get("r2_fixed") is not None else ""
        rec.append(("Held-out R² (grade model)", head +
                    (f"mean of {ns} splits {d['r2_outcome']:.1%}, range {lo_:.1%} to {hi_:.1%}" if ns
                     else f"{d['r2_outcome']:.1%}")))
    story.append(_kv(rec))

    story.append(Paragraph("Logical breakdown", S["h1"]))
    lo, hi = d.get("ite_ci") or (0, 0)
    cate = d.get("cate") or {}
    parts = d.get("impact_parts") or {}
    story.append(_kv([
        ("Baseline grade (no course effect)", f"{d.get('base_grade', 0.5):.3f}"),
        ("Course features (visual / practical / structured)",
         f"{d.get('C_vis', .5):.2f} / {d.get('C_prac', .5):.2f} / {d.get('C_struct', .5):.2f}"),
        ("Effect per +1.0 of each feature (this profile)",
         " / ".join(f"{cate.get(k, 0):+.3f}" for k in ("C_vis", "C_prac", "C_struct"))),
        ("Contribution of each feature to the impact",
         " / ".join(f"{k} {v:+.4f}" for k, v in parts.items()) or "n/a"),
        ("95% interval of impact", f"[{lo:+.4f}, {hi:+.4f}]"),
        ("Predicted grade impact", f"{iv:+.4f} ({iv * 100:+.2f}%)"),
        ("Final predicted grade", f"{d.get('base_grade', 0):.3f} {'+' if iv >= 0 else '−'} {abs(iv):.4f} = "
                                  f"{d.get('predicted_grade', 0):.3f}")]))

    # ------------------------------------------------------------- 2. match + comparison
    story.append(PageBreak())
    story.append(Paragraph("Learning-style match and course comparison", S["h1"]))
    bf = course_features.get(best, {})
    sm = style_match(profile, bf)
    struct_row = (["Global (structured)", f"{profile['global']:.2f}"] if _match.STRUCT_POLARITY == "global"
                  else ["Sequential (structured)", f"{1 - profile['global']:.2f}"])
    story.append(Paragraph(f"Match for {escape(best)}: 1 − |your score − course feature|. Structured-course "
                           f"polarity: {escape(_match.STRUCT_POLARITY)} ({escape(_match.POLARITY_SOURCE)}).", S["note"]))
    story.append(_table(["Pole", "Your score", "Course feature", "Match"], [
        ["Visual", f"{profile['visual']:.2f}", f"{bf.get('C_vis', .5):.2f}", f"{sm['Visual']:.2f}"],
        ["Sensing (practical)", f"{profile['sensing']:.2f}", f"{bf.get('C_prac', .5):.2f}", f"{sm['Sensing']:.2f}"],
        struct_row + [f"{bf.get('C_struct', .5):.2f}", f"{sm['Global']:.2f}"],
        ["Active (proxy, no course feature)", f"{profile['active']:.2f}", "0.50", f"{sm['Active']:.2f}"]],
        [0.36, 0.2, 0.22, 0.22]))

    story.append(Paragraph("Comparative impact results (all courses)", S["h2"]))
    rows, hl = [], []
    order = sorted(comparison_results.items(), key=lambda kv: -kv[1].get("ite", 0))
    for i, (c, dd) in enumerate(order, start=1):
        clo, chi = dd.get("ite_ci") or (0, 0)
        status = ("recommended" if c == best else
                  "tied with best" if dd.get("tied_with_best") else
                  "clearly lower" if dd.get("tied_with_best") is False else "")
        if c != best and status and dd.get("p_vs_best") is not None:
            _pv = float(dd["p_vs_best"])
            status += f" (p = {_pv:.3f})" if _pv >= 0.001 else " (p < 0.001)"
        if not dd.get("has_evidence", True):
            status = (status + "; no content evidence").strip("; ")
        rows.append([c, f"{dd.get('C_vis', .5):.2f} / {dd.get('C_prac', .5):.2f} / {dd.get('C_struct', .5):.2f}",
                     f"{dd.get('ite', 0):+.4f}", f"[{clo:+.3f}, {chi:+.3f}]", f"{dd.get('predicted_grade', 0):.3f}",
                     f"{dd.get('fit_score', 0):.2f}", status])
        if c == best:
            hl.append(i)
    story.append(_table(["Course", "Vis / Prac / Struct", "Impact", "95% CI", "Final grade", "Style fit", "Status"],
                        rows, [0.22, 0.15, 0.1, 0.16, 0.1, 0.08, 0.19], highlight_rows=hl))
    story.append(Paragraph("Impact = predicted change in final grade (0–1 scale) versus the average course in the "
                           "dataset. Courses are compared with a paired test on the difference of their impacts; "
                           "'tied with best' means the difference is not statistically clear. p = paired test against the best course; "
                           "a course with a similar impact can still be 'clearly lower' when its impact is estimated "
                           "more precisely (narrower interval, more consistent syllabus extraction).", S["note"]))

    # ------------------------------------------------------------- 3. sources + resources
    story.append(Paragraph("Source traceability", S["h1"]))
    src_rows = []
    for c, dd in comparison_results.items():
        url_disp, status = describe_source(dd.get("source_url", ""), dd.get("source_tier", ""), maxlen=400)
        src_rows.append([c, url_disp, dd.get("source_label", ""), status])
    story.append(_table(["Course", "Source", "Source type", "Evidence"], src_rows, [0.2, 0.46, 0.17, 0.17]))

    story.append(Paragraph(f"Suggested learning resources: {escape(best)}", S["h2"]))
    res_rows = []
    for plat, lst in get_learning_resources_with_urls(best).items():
        for name, url in lst:
            res_rows.append([plat, name, url or ""])
    if res_rows:
        story.append(_table(["Platform", "Resource", "Link"], res_rows, [0.18, 0.4, 0.42]))

    # ------------------------------------------------------------- 4. figures
    story.append(PageBreak())
    story.append(Paragraph("Multi-course cognitive overlay", S["h1"]))
    try:
        of = draw_multi_course_overlay(profile, course_features, comparison_results, student_name,
                                       best_course=best, pdf_mode=True)
    except Exception:
        of = simple_fig
    img = _fig_image(of)
    if img is not None:
        story.append(img)
    story.append(PageBreak())
    story.append(Paragraph("Cognitive graph", S["h1"]))
    try:
        img = _fig_image(draw_cognitive_graph(cg, comparison_results, profile,
                                              title=f"Cognitive Graph: {student_name}", pdf_mode=True))
        if img is not None:
            story.append(img)
    except Exception as e:
        story.append(Paragraph(f"Graph rendering failed: {escape(str(e))}", S["note"]))

    # ------------------------------------------------------------- 5. Graph RAG, every course
    if graph_store is not None:
        g_courses = []
        for c in [best] + [c for c in courses if c != best]:
            try:
                if graph_store.topics(c):
                    g_courses.append(c)
            except Exception:
                pass
        for gi, c in enumerate(g_courses, start=1):
            story.append(PageBreak())
            story.append(Paragraph(f"Graph RAG {gi}/{len(g_courses)}: {escape(c)}"
                                   + ("  (recommended)" if c == best else ""), S["h1"]))
            dd = comparison_results.get(c, {})
            url_disp, status = describe_source(dd.get("source_url", ""), dd.get("source_tier", ""), maxlen=400)
            story.append(_kv([("Source", url_disp), ("Evidence status", status),
                              ("Features used by the causal model (vis / prac / struct)",
                               f"{dd.get('C_vis', .5):.2f} / {dd.get('C_prac', .5):.2f} / {dd.get('C_struct', .5):.2f}")]))
            try:
                gf = graph_features(graph_store, c)
                ev = gf.get("evidence", {}) or {}
                story.append(Paragraph("Features computed from the graph", S["h2"]))
                story.append(_table(["Feature", "Graph value", "Evidence topics"], [
                    [k, "n/a" if gf.get(k) is None else f"{gf[k]:.3f}", ", ".join(ev.get(k, [])) or "no evidence topics"]
                    for k in ("C_vis", "C_prac", "C_struct")], [0.14, 0.14, 0.72]))
                story.append(Paragraph(f"{gf.get('n_topics', 0)} topics. Graph values are the share of topics with "
                                       "visual delivery, hands-on delivery, or a prerequisite chain.", S["note"]))
                _diff = [k for k in ("C_vis", "C_prac", "C_struct")
                         if gf.get(k) is not None and abs(float(gf[k]) - float(dd.get(k, .5))) > 0.3]
                if _diff:
                    story.append(Paragraph(
                        "Cross-check: the causal model uses the LLM-vote features from the syllabus text; the graph "
                        "values come only from topics with an explicit delivery mode or prerequisite in the extracted "
                        f"graph. They differ by more than 0.30 on {', '.join(_diff)}, so treat "
                        f"{'that feature' if len(_diff) == 1 else 'those features'} as less certain for this course "
                        "(this uncertainty is already part of the paired test).", S["note"]))
            except Exception:
                pass
            try:
                cnt = entity_counts(graph_store, c)
                story.append(Paragraph("Entities in the course graph", S["h2"]))
                story.append(_table(["Entity type", "Count"], sorted(([k, str(v)] for k, v in cnt.items()),
                                                                     key=lambda r: -int(r[1])), [0.4, 0.2]))
            except Exception:
                pass
            try:
                img = _fig_image(draw_graphrag(graph_store, c, profile, pdf_mode=True), max_h=13 * cm)
                if img is not None:
                    story.append(CondPageBreak(13.5 * cm))
                    story.append(img)
            except Exception:
                pass
            try:
                tri = triples_table(graph_store, c, profile, top_k=triples_top_k)
            except Exception:
                tri = []
            if tri:
                try:   # list retrieved facts in retrieval-rank order (FSLSM-aware), not raw flow order
                    from cognet.graph.store import retrieve_with_scores
                    ranked, _ = retrieve_with_scores(graph_store, c, profile, top_k=triples_top_k)
                    pos = {(x["head"], x["rel"], x["tail"]): i for i, x in enumerate(ranked)}
                    fitm = {(x["head"], x["rel"], x["tail"]): x.get("fit", 0.0) for x in ranked}
                except Exception:
                    pos, fitm = {}, {}
                used = sorted([r for r in tri if r["retrieved"]],
                              key=lambda r: pos.get((r["head"], r["relation"], r["tail"]), 999))
                rest = [r for r in tri if not r["retrieved"]]
                story.append(CondPageBreak(4 * cm))
                story.append(Paragraph(f"Facts retrieved for the explanation ({len(used)}, FSLSM-aware ranking)",
                                       S["h2"]))
                story.append(_table(["#", "Fact (head – relation → tail)", "Profile fit", "p", "flow"],
                                    [[str(i), f"{r['head']} – {r['relation'].lower().replace('_', ' ')} → {r['tail']}",
                                      f"{fitm.get((r['head'], r['relation'], r['tail']), 0):.2f}",
                                      f"{r['p']:.3f}", f"{r['flow']:.4f}"] for i, r in enumerate(used, 1)],
                                    [0.06, 0.6, 0.12, 0.1, 0.12]))
                story.append(Paragraph("Ranking = flow × (1 + profile fit). Profile fit adds your visual, sensing and "
                                       "structured-pole scores for each delivery mode or prerequisite chain the topic "
                                       "has, so topics taught the way you learn are retrieved first.", S["note"]))
                story.append(CondPageBreak(4 * cm))
                story.append(Paragraph(f"Complete triple table ({len(tri)} triples; retrieved rows highlighted)",
                                       S["h2"]))
                story.append(Paragraph("p = transition probability of the edge after FSLSM re-weighting; "
                                       "flow = attention of the head node × p.", S["note"]))
                allrows = used + rest
                story.append(_table(
                    ["Head", "Head type", "Relation", "Tail", "Tail type", "p", "flow", "Used"],
                    [[r["head"], r.get("head_type", ""), r["relation"].lower().replace("_", " "), r["tail"],
                      r.get("tail_type", ""), f"{r['p']:.3f}", f"{r['flow']:.4f}", "yes" if r["retrieved"] else ""]
                     for r in allrows],
                    [0.2, 0.09, 0.12, 0.25, 0.09, 0.08, 0.09, 0.08],
                    highlight_rows=list(range(1, len(used) + 1))))


    # ------------------------------------------------------------- 6. retrieval log
    if retrieval_log:
        story.append(PageBreak())
        story.append(Paragraph("Retrieval log", S["h1"]))
        story.append(Paragraph("Every step of the syllabus search and RAG pipeline for this run. Green = usable "
                               "source, amber = generic/curated fallback, red = rejected or failed.", S["note"]))
        rows = []
        for i, line in enumerate(retrieval_log, 1):
            col = _log_colour(str(line))
            txt = escape(str(line))
            rows.append([_p(str(i), "mono"), Paragraph(f'<font color="{col}">{txt}</font>', S["mono"])])
        story.append(_table(["#", "Log entry"], rows, [0.06, 0.94]))

    # ------------------------------------------------------------- 7. reasoning trace
    story.append(PageBreak())
    story.append(Paragraph("Reasoning trace", S["h1"]))
    trace = [str(x) for x in (getattr(cg, "reasoning_trace", None) or [])]
    if trace:
        story.append(_table(["#", "Step"], [[str(i), _p(t.strip(), "mono")] for i, t in enumerate(trace, 1)],
                            [0.06, 0.94]))

    # ------------------------------------------------------------- 8. explanation
    story.append(CondPageBreak(10 * cm))
    story.append(Paragraph("Master causal explanation", S["h1"]))
    for para in [p.strip() for p in re.split(r"\n\s*\n", str(explanation or "")) if p.strip()]:
        story.append(Paragraph(escape(para).replace("\n", " "), S["expl"]))
    try:
        from cognet.faithfulness import LAST_FAITHFULNESS as _F
    except Exception:
        _F = {}
    if _F and _F.get("course") == best and _F.get("n_claims"):
        story.append(Paragraph("Explanation faithfulness check", S["h2"]))
        story.append(_kv([
            ["Checkable claims", f"{_F['n_claims']} in {_F['sentences_with_claims']} of {_F['n_sentences']} sentences"],
            ["Supported", str(_F["supported"])],
            ["Contradicted (wrong number, side or direction)", str(_F["contradicted"])],
            ["Content claim not found in course graph", str(_F["not_found"])],
            ["Faithfulness", f"{_F['faithfulness']:.0%}"],
            ["Explanation source", "LLM" if _F.get("source") == "llm" else "template fallback"]]))
        bad = [c for c in _F.get("claims", []) if c["label"] != "supported"][:6]
        if bad:
            story.append(_table(["Type", "Claim", "Result"],
                                [[c["type"], c["claim"], c["label"].replace("_", " ")] for c in bad],
                                [0.16, 0.62, 0.22]))

    class _C(_NumberedCanvas):
        footer_left = f"CogNet Advisor Report · {student_name} · {best}"
    doc.build(story, canvasmaker=_C)
    buf.seek(0)
    return buf
