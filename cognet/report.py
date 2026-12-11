"""PDF report (SECTION 12)."""
import matplotlib.pyplot as plt
import os
import textwrap
from PIL import Image
from io import BytesIO
from matplotlib.backends.backend_pdf import PdfPages
from cognet.sources import clean_source_url, describe_source, get_learning_resources_with_urls
from cognet.causal.match import style_match
import cognet.causal.match as _match
from cognet.graph.store import triples_table
from cognet.viz_graph import draw_cognitive_graph, draw_graphrag, draw_multi_course_overlay


# SECTION 12: PDF REPORT
def _generate_pdf_report_matplotlib(profile, comparison_results, explanation, cg, simple_fig,
                        student_name, country, degree, semester, university,
                        courses, course_features, logo_path=None, graph_store=None):
    buffer = BytesIO()
    grag_fig = None
    g_course = None
    if graph_store is not None:                              # Graph RAG pages: recommended course, else any course with a graph
        for cand in [cg.best_course] + list(courses):
            try:
                if cand and graph_store.topics(cand):
                    g_course = cand
                    break
            except Exception:
                pass
    try:
        if g_course:
            grag_fig = draw_graphrag(graph_store, g_course, profile, pdf_mode=True)
    except Exception:
        grag_fig = None
    tri_rows = []
    if grag_fig is not None:
        try:
            tri_rows = triples_table(graph_store, g_course, profile)
        except Exception:
            tri_rows = []
    off = (1 if grag_fig is not None else 0) + (1 if tri_rows else 0)
    TOTAL_PAGES = 7 + off

    def new_page():
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        return fig, ax

    def footer(fig, n):
        plt.figtext(0.5, 0.01, f"Page {n} of {TOTAL_PAGES}", ha='center', fontsize=9)

    def draw_table(ax, y, title, headers, data, col_widths,
                   title_fs=12, data_fs=8, bbox_w=0.9, row_h=0.038):
        ax.text(0.5, y, title, fontsize=title_fs, fontweight='bold',
                ha='center', va='top', transform=ax.transAxes)
        ty = y - 0.04
        
        # FIX: Auto-wrap text to prevent overlapping
        wrapped_data = []
        max_lines = 1
        for row in data:
            wrapped_row = []
            for i, cell in enumerate(row):
                # Estimate character width based on column width
                wrap_width = max(10, int(col_widths[i] * 60))
                wc = textwrap.fill(str(cell), width=wrap_width, 
                                   break_long_words=True, break_on_hyphens=True)
                lines = wc.count('\n') + 1
                if lines > max_lines:
                    max_lines = lines
                wrapped_row.append(wc)
            wrapped_data.append(wrapped_row)
            
        n_rows = len(wrapped_data) + 1
        # Dynamically adjust row height if multi-line
        actual_row_h = max(0.03, row_h * (max_lines / 1.5)) 
        table_h = max(0.10, actual_row_h * n_rows)
        
        colours = [['#d3d3d3'] * len(headers)] + \
                  [['white'] * len(headers) for _ in range(len(wrapped_data))]
        t = ax.table(cellText=[headers] + wrapped_data, loc='center',
                     bbox=[0.5 - bbox_w/2, ty - table_h, bbox_w, table_h],
                     cellColours=colours, colWidths=col_widths)
        t.auto_set_font_size(False)
        t.set_fontsize(data_fs)
        t.scale(1, 1.2)
        for c in range(len(headers)):
            t[(0, c)].set_text_props(fontweight='bold', ha='center')
        return ty - table_h - 0.05

    def truncate_middle(s, length=40):
        if len(s) <= length:
            return s
        return s[:length//2] + "..." + s[-length//2:]

    def justify_text(text, width=85):
        lines = textwrap.wrap(text, width=width)
        justified_lines = []
        for i, line in enumerate(lines):
            if i == len(lines) - 1:
                justified_lines.append(line)
                continue
            words = line.split()
            if len(words) <= 1:
                justified_lines.append(line)
                continue
            total_chars = sum(len(w) for w in words)
            total_spaces_needed = width - total_chars
            space_per_gap = total_spaces_needed // (len(words) - 1)
            extra_spaces = total_spaces_needed % (len(words) - 1)
            
            justified = words[0]
            for j in range(1, len(words)):
                spaces = space_per_gap + (1 if j <= extra_spaces else 0)
                justified += " " * spaces + words[j]
            justified_lines.append(justified)
        return "\n".join(justified_lines)

    with PdfPages(buffer) as pdf:
        # ---------------- PAGE 1: Header + Profile + Recommendation + Logic ----------------
        fig, ax = new_page()
        lp = False
        if logo_path and os.path.exists(logo_path):
            try:
                img = Image.open(logo_path).convert('RGB')
                img.thumbnail((120, 120))
                ax.imshow(img, extent=[0.05, 0.05 + 120/850, 0.92, 0.92 + 120/1100],
                          aspect='auto', zorder=10, transform=ax.transAxes)
                lp = True
            except Exception:
                pass
        ys = 0.88 if lp else 0.95
        ax.text(0.05, ys, "CogNet Advisor Report", fontsize=18, fontweight='bold',
                ha='left', va='top', transform=ax.transAxes)
        ax.text(0.05, ys - 0.04,
                "Cognitive Graph-Based Personalized Course Recommendation using FSLSM",
                fontsize=11, ha='left', va='top', transform=ax.transAxes)
        ax.text(0.05, ys - 0.08, "="*70, fontsize=10, ha='left', va='top',
                transform=ax.transAxes)
        iy = ys - 0.15
        for i, line in enumerate([f"Student: {student_name}", f"Country: {country}",
                                  f"Degree: {degree}", f"Year of study: {semester}",
                                  f"University: {university if university else 'N/A'}"]):
            ax.text(0.05, iy - i*0.04, line, fontsize=11, ha='left', va='top',
                    transform=ax.transAxes)
        yp = iy - 5*0.04 - 0.06

        prof_data = [[k.title(), f"{profile[k]:.3f}"]
                     for k in ['visual', 'verbal', 'sensing', 'intuitive',
                               'active', 'reflective', 'global', 'sequential']]
        yp = draw_table(ax, yp, "LEARNING STYLE PROFILE",
                        ["Style", "Score"], prof_data, [0.5, 0.5])

        d = comparison_results[cg.best_course]
        iv = d.get('ite', 0.0)
        if abs(iv) < 1e-6: iv = 0.0
        iv_pct = iv * 100
        rec = [["Course", cg.best_course],
               ["Predicted Grade Impact", f"{iv:+.4f} ({iv_pct:+.2f}%)"],
               ["Final Predicted Grade", f"{d.get('predicted_grade', 0):.3f}"],
               ["Credit Hours", d.get('credit_hours', 'Unknown')],
               ["Source", d.get('source_label', '')]]
        if d.get('rscore') is not None:
            rec.append(["Held-out R-score (course effects)", f"{d['rscore']:+.4f}"])
        if d.get('r2_outcome') is not None:
            rec.append(["Held-out R2 (grade model)", f"{d['r2_outcome']:.1%}"])
        yp = draw_table(ax, yp, "RECOMMENDED COURSE", ["Attribute", "Value"],
                   rec, [0.5, 0.5])

        logic_data = [
            ["Baseline Grade (no course effect)", f"{d.get('base_grade', 0.5):.3f}"],
            ["Course features (visual / practical / structured)",
             f"{d.get('C_vis', 0.5):.2f} / {d.get('C_prac', 0.5):.2f} / {d.get('C_struct', 0.5):.2f}"],
            ["Effect per +1.0 (visual / practical / structured)",
             " / ".join(f"{(d.get('cate') or {}).get(k, 0):+.3f}" for k in ("C_vis", "C_prac", "C_struct"))],
            ["95% interval of impact",
             f"[{(d.get('ite_ci') or (0, 0))[0]:+.3f}, {(d.get('ite_ci') or (0, 0))[1]:+.3f}]"],
            ["Predicted Grade Impact", f"{iv:+.4f} ({iv_pct:+.2f}%)"],
            ["Final Predicted Grade", f"{d.get('predicted_grade', 0):.3f}"]
        ]
        # Renamed to LOGICAL BREAKDOWN
        draw_table(ax, yp, "LOGICAL BREAKDOWN", ["Variable", "Value"],
                   logic_data, [0.6, 0.4], data_fs=8)

        footer(fig, 1)
        pdf.savefig(fig, dpi=150, bbox_inches='tight')
        plt.close(fig)

        # ---------------- PAGE 2: Match + Impact ----------------
        fig, ax = new_page()
        ax.text(0.05, 0.95, "LEARNING STYLE MATCH & Impact COMPARISON",
                fontsize=14, fontweight='bold', ha='left', va='top', transform=ax.transAxes)
        bf = course_features[cg.best_course]
        sm = style_match(profile, bf)
        match_data = [
            ["Visual", f"{profile['visual']:.2f}", f"{bf.get('C_vis', 0.5):.2f}", f"{sm['Visual']:.2f}"],
            ["Sensing (Practical)", f"{profile['sensing']:.2f}", f"{bf.get('C_prac', 0.5):.2f}", f"{sm['Sensing']:.2f}"],
            ([f"Global (Structured)", f"{profile['global']:.2f}"] if _match.STRUCT_POLARITY == "global" else
             [f"Sequential (Structured)", f"{1 - profile['global']:.2f}"])
            + [f"{bf.get('C_struct', 0.5):.2f}", f"{sm['Global']:.2f}"],
            ["Active (proxy)", f"{profile['active']:.2f}", "0.50", f"{sm['Active']:.2f}"],
        ]
        yp = 0.88
        yp = draw_table(ax, yp, "LEARNING STYLE MATCH (1 - |you - course|)",
                        ["Pole", "Your Score", "Course Feature", "Match"],
                        match_data, [0.28, 0.22, 0.25, 0.25])

        ite_data = []
        for c, dd in comparison_results.items():
            m = "*" if c == cg.best_course else " "
            v = dd.get('ite', 0.0)
            if abs(v) < 1e-6: v = 0.0
            v_pct = v * 100
            ite_data.append([f"{m} {c}", f"{dd.get('C_vis', 0.5):.2f}", 
                             f"{dd.get('base_grade', 0.5):.3f}",
                             f"{v:+.4f}", f"{v_pct:+.2f}%",
                             f"{dd.get('predicted_grade', 0):.3f}"])
        
        draw_table(ax, yp, "COMPARATIVE Impact RESULTS",
                   ["Course", "C_vis", "Base Grade", "Impact", "Impact (%)", "Final Grade"],
                   ite_data, [0.25, 0.15, 0.15, 0.15, 0.15, 0.15], data_fs=7)
        footer(fig, 2)
        pdf.savefig(fig, dpi=150, bbox_inches='tight')
        plt.close(fig)

        # ---------------- PAGE 3: Sources + Resources ----------------
        fig, ax = new_page()
        ax.text(0.05, 0.95, "SOURCE TRACEABILITY & LEARNING RESOURCES",
                fontsize=14, fontweight='bold', ha='left', va='top', transform=ax.transAxes)
        sd = []
        for c, dd in comparison_results.items():
            url_disp, pdf_status = describe_source(dd.get('source_url', ''), dd.get('source_tier', ''), maxlen=44)
            sd.append([c, url_disp, dd.get('source_label', ''), pdf_status])
        yp = 0.88
        yp = draw_table(ax, yp, "SCRAPED SOURCES",
                        ["Course", "Source", "Source Type", "Evidence"],
                        sd, [0.22, 0.38, 0.22, 0.18])
        
        ax.text(0.5, yp, "SUGGESTED LEARNING RESOURCES",
                fontsize=12, fontweight='bold', ha='center', va='top', transform=ax.transAxes)
        yp -= 0.05
        
        resources_urls = get_learning_resources_with_urls(cg.best_course)
        for plat, courses_list in resources_urls.items():
            ax.text(0.06, yp, f"▸ {plat}", fontsize=9, fontweight='bold',
                    ha='left', va='top', transform=ax.transAxes, color='#1565C0')
            yp -= 0.025
            for cn, _ in courses_list:
                ax.text(0.10, yp, f"• {cn}", fontsize=8, ha='left', va='top',
                        transform=ax.transAxes)
                yp -= 0.022
            yp -= 0.010
        footer(fig, 3)
        pdf.savefig(fig, dpi=150, bbox_inches='tight')
        plt.close(fig)

        # ---------------- PAGE 4: Multi-Course Overlay ----------------
        try:
            of = draw_multi_course_overlay(profile, course_features, comparison_results, student_name,
                                           best_course=cg.best_course, pdf_mode=True)
        except Exception:
            of = simple_fig
            of.tight_layout()
        plt.figtext(0.5, 0.01, f"Page 4 of {TOTAL_PAGES}", ha='center', fontsize=9)
        pdf.savefig(of, dpi=150, bbox_inches='tight')
        plt.close(of)

        # ---------------- PAGE 5: Comprehensive Graph ----------------
        try:
            cf = draw_cognitive_graph(cg, comparison_results, profile,
                                      title=f"Cognitive Graph: {student_name}", pdf_mode=True)
            plt.figtext(0.5, 0.01, f"Page 5 of {TOTAL_PAGES}", ha='center', fontsize=9)
            pdf.savefig(cf, dpi=150, bbox_inches='tight')
            plt.close(cf)
        except Exception as e:
            fig, ax = new_page()
            ax.text(0.5, 0.5, f"Graph rendering failed: {e}\n"
                              f"See reasoning trace on Page 6.",
                    ha='center', va='center', fontsize=11, transform=ax.transAxes)
            footer(fig, 5)
            pdf.savefig(fig, dpi=150, bbox_inches='tight')
            plt.close(fig)

        # ---------------- PAGE 6 (optional): Graph RAG ----------------
        if grag_fig is not None:
            plt.figtext(0.5, 0.01, f"Page 6 of {TOTAL_PAGES}", ha='center', fontsize=9)
            pdf.savefig(grag_fig, dpi=150, bbox_inches='tight')
            plt.close(grag_fig)

        # ---------------- PAGE 7 (optional): Graph RAG triples ----------------
        if tri_rows:
            fig, ax = new_page()
            ax.text(0.05, 0.96, f"GRAPH RAG: ENTITIES AND TRIPLES ({g_course})", fontsize=13, fontweight='bold',
                    ha='left', va='top', transform=ax.transAxes)
            shown = tri_rows[:30]
            ax.text(0.05, 0.925, f"{len(shown)} of {len(tri_rows)} triples, ranked by flow = attention x probability "
                    "(full list in the app / CSV)", fontsize=9, color="#444", ha="left", va="top", transform=ax.transAxes)
            data = [[textwrap.shorten(r["head"], 24, placeholder="…"), r["relation"].lower().replace("_", " "),
                     textwrap.shorten(r["tail"], 46, placeholder="…"), str(r["tail_type"]), f'{r["p"]:.2f}', f'{r["flow"]:.3f}',
                     "yes" if r["retrieved"] else ""] for r in shown]
            heads = ["Head", "Relation", "Tail", "Type", "p", "flow", "Used"]
            cw = [0.21, 0.09, 0.40, 0.09, 0.07, 0.08, 0.06]
            rh = 0.027
            t = ax.table(cellText=[heads] + data, colWidths=cw, cellLoc="left", loc="upper left",
                         bbox=[0.05, 0.90 - rh * (len(data) + 1), 0.90, rh * (len(data) + 1)])
            t.auto_set_font_size(False); t.set_fontsize(8.5)
            for (r_, c_), cell in t.get_celld().items():
                cell.set_edgecolor("#D5D9DE"); cell.set_linewidth(0.6)
                cell.PAD = 0.04
                if r_ == 0:
                    cell.set_facecolor("#2F3A45"); cell.get_text().set_color("white"); cell.get_text().set_fontweight("bold")
                elif r_ % 2 == 0:
                    cell.set_facecolor("#F3F5F7")
            footer(fig, 6 + (1 if grag_fig is not None else 0))
            pdf.savefig(fig, dpi=150, bbox_inches='tight')
            plt.close(fig)

        # ---------------- Reasoning Trace ----------------
        fig, ax = new_page()
        ax.text(0.05, 0.95, "REASONING TRACE",
                fontsize=14, fontweight='bold', ha='left', va='top', transform=ax.transAxes)
        trace_lines = []
        for line in cg.reasoning_trace:
            for wrapped in textwrap.wrap(line, width=105):
                trace_lines.append(wrapped)
        trace_text = "\n".join(trace_lines[:45])
        ax.text(0.05, 0.90, trace_text, fontsize=7.5, ha='left', va='top',
                transform=ax.transAxes, fontfamily='monospace')
        footer(fig, 6 + off)
        pdf.savefig(fig, dpi=150, bbox_inches='tight')
        plt.close(fig)

        # ---------------- PAGE 7: Master Explanation ----------------
        fig, ax = new_page()
        ax.text(0.05, 0.95, "MASTER CAUSAL EXPLANATION",
                fontsize=14, fontweight='bold', ha='left', va='top', transform=ax.transAxes)
        
        justified_expl = justify_text(explanation, width=85)
        
        ax.text(0.05, 0.88, justified_expl, fontsize=10, ha='left', va='top',
                multialignment='left', transform=ax.transAxes, linespacing=1.5,
                fontfamily='sans-serif')
                
        footer(fig, 7 + off)
        pdf.savefig(fig, dpi=150, bbox_inches='tight')
        plt.close(fig)

    buffer.seek(0)
    return buffer


def generate_pdf_report(*args, **kwargs):
    """ReportLab report (flowing layout, full Graph RAG, retrieval log). Falls back to the matplotlib report if
    ReportLab is missing or fails, so the download button never breaks."""
    try:
        from cognet.report_rl import generate_pdf_report as _rl
        return _rl(*args, **kwargs)
    except Exception as e:  # noqa: BLE001
        import warnings
        warnings.warn(f"ReportLab report failed ({type(e).__name__}: {e}); using the matplotlib report.")
        kwargs.pop("retrieval_log", None)
        kwargs.pop("triples_top_k", None)
        return _generate_pdf_report_matplotlib(*args, **kwargs)
