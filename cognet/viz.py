"""Matplotlib/NetworkX renderings of the multi-course overlay and the cognitive graph (SECTIONS 7 and 9).
NetworkX is used for DRAWING only; the knowledge store is cognet.graph.store."""
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from cognet.fslsm import get_dominant_poles
from cognet.sources import detect_course_source


# SECTION 7: MULTI-COURSE GRAPH
def visualize_multi_course_graph(profile, course_features, comparison_results, student_name,
                                  student_country=None, student_university=None):
    G = nx.Graph()
    G.add_node(student_name, type="student")
    dom = get_dominant_poles(profile)
    dl = {
        "Visual": f"{dom['Input'][0]} ({dom['Input'][1]:.2f})",
        "Sensing": f"{dom['Perception'][0]} ({dom['Perception'][1]:.2f})",
        "Active": f"{dom['Processing'][0]} ({dom['Processing'][1]:.2f})",
        "Global": f"{dom['Understanding'][0]} ({dom['Understanding'][1]:.2f})"
    }
    ps = {"Visual": profile["visual"], "Sensing": profile["sensing"],
          "Active": profile["active"], "Global": profile["global"]}
    
    display_scores = {
        "Visual": dom['Input'][1],
        "Sensing": dom['Perception'][1],
        "Active": dom['Processing'][1],
        "Global": dom['Understanding'][1]
    }
    
    for p, lbl in dl.items():
        G.add_node(p, type="pole", score=display_scores[p], label=lbl)
        G.add_edge(student_name, p, weight=ps[p], style="solid", color="gray")
        
    sc = {"regional": "#2ECC71", "international": "#3498DB", "semantic": "#F1C40F"}
    color_map = {}
    for cname, feats in course_features.items():
        st, _ = detect_course_source(feats.get('source_url', 'Unknown'),
                                     student_country or "Other", student_university)
        color = sc.get(st, "#FF5722")
        color_map[cname] = color
        G.add_node(cname, type="course", color=color)
        p2f = {"Visual": "C_vis", "Sensing": "C_prac", "Global": "C_struct"}
        for p, fk in p2f.items():
            if fk in feats:
                ms = profile.get(p.lower(), 0.5) * feats[fk]
                if ms > 0.01:
                    G.add_edge(p, cname, weight=ms, style="dashed", color=color)
        a_score = profile.get("active", 0.5) * 0.5
        if a_score > 0.01:
            G.add_edge("Active", cname, weight=a_score, style="dashed", color=color)
    pos = {student_name: (0, 0)}
    poles = ["Visual", "Sensing", "Active", "Global"]
    angles = np.linspace(0, 2*np.pi, len(poles), endpoint=False)
    for i, p in enumerate(poles):
        pos[p] = (np.cos(angles[i]), np.sin(angles[i]))
    nc = len(course_features)
    if nc > 0:
        ca = np.linspace(0, 2*np.pi, nc, endpoint=False)
        for i, c in enumerate(course_features.keys()):
            pos[c] = (2.2*np.cos(ca[i]), 2.2*np.sin(ca[i]))
    fig, ax = plt.subplots(figsize=(18, 14))
    nx.draw_networkx_nodes(G, pos, nodelist=[student_name], node_color="#2E7D32",
                          node_size=3500, edgecolors="black", linewidths=2, ax=ax)
    pole_n = [n for n in G.nodes if G.nodes[n].get("type") == "pole"]
    nx.draw_networkx_nodes(G, pos, nodelist=pole_n, node_color="#5D6D7E",
                          node_size=2200, edgecolors="black", linewidths=1.5, ax=ax)
    course_n = [n for n in G.nodes if G.nodes[n].get("type") == "course"]
    cc_list = [G.nodes[n].get("color", "#FF5722") for n in course_n]
    nx.draw_networkx_nodes(G, pos, nodelist=course_n, node_color=cc_list,
                          node_size=2500, edgecolors="black", linewidths=2, alpha=0.9, ax=ax)
    solid = [(u, v) for u, v, d in G.edges(data=True) if d.get("style") == "solid"]
    if solid:
        nx.draw_networkx_edges(G, pos, edgelist=solid, width=2.0, alpha=0.6,
                              edge_color="gray", ax=ax)
    dashed = [(u, v) for u, v, d in G.edges(data=True) if d.get("style") == "dashed"]
    for u, v in dashed:
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], width=2.0, alpha=0.9,
                              edge_color=G[u][v].get("color", "black"),
                              style="dashed", ax=ax)
    labels = {}
    for n in G.nodes:
        if n == student_name:
            labels[n] = student_name
        elif G.nodes[n].get("type") == "pole":
            labels[n] = G.nodes[n].get("label", n)
        else:
            labels[n] = n
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=10, font_weight="bold", ax=ax)
    el = {(u, v): f"{G[u][v].get('weight', 0):.2f}"
          for u, v in dashed if G[u][v].get('weight', 0) > 0.01}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=el, font_size=8,
                                 label_pos=0.5, rotate=False, ax=ax)
    for p, s in display_scores.items():
        x, y = pos[p]
        ax.text(x, y - 0.18, f"{s:.2f}", fontsize=8, ha='center', va='center',
                color='black', fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))
    legend = [
        Line2D([0], [0], marker='o', color='w', label='Student',
               markerfacecolor='#2E7D32', markersize=15),
        Line2D([0], [0], marker='o', color='w', label='FSLSM Poles',
               markerfacecolor='#5D6D7E', markersize=15),
    ]
    for c, clr in color_map.items():
        ite_val = comparison_results.get(c, {}).get("ite", 0)
        cred = course_features.get(c, {}).get("credit_hours", "N/A")
        legend.append(Line2D([0], [0], color=clr, lw=4, linestyle='--',
                             label=f"{c} (Impact: {ite_val:+.4f}, Credits: {cred})"))
    legend += [
        Line2D([0], [0], color=sc["regional"], lw=4, linestyle='--', label="Regional Course"),
        Line2D([0], [0], color=sc["international"], lw=4, linestyle='--', label="International Course"),
        Line2D([0], [0], color=sc["semantic"], lw=4, linestyle='--', label="Semantic Estimation"),
    ]
    ax.legend(handles=legend, loc='upper left', bbox_to_anchor=(1, 1), fontsize=9)
    ax.set_title(f"Multi-Course Cognitive Overlay: {student_name}\n"
                 f"(Green=Regional, Blue=International, Yellow=Semantic)",
                 fontsize=13, pad=20)
    ax.axis("off")
    plt.tight_layout()
    return fig


# SECTION 9: COMPREHENSIVE GRAPH VIZ
def visualize_comparative_cognitive_graph(cg, profile, comparison_results,
                                          title="Comprehensive Cognitive Graph",
                                          save_files=False, filename_base="cognitive_graph",
                                          pdf_mode=False):
    student_name = cg.student_name
    G = nx.DiGraph()
    for n in cg.V:
        G.add_node(n, attention=cg.a.get(n, 0.0))
    for e in cg.E:
        G.add_edge(e["from"], e["to"], prob=e["prob"],
                   is_recommended_path=e.get("is_recommended_path", False),
                   ite=e.get("ite", 0), relation=e.get("relation", ""))
    colors = {
        "student": "#E8F5E9", "student_border": "#2E7D32",
        "context": "#E3F2FD", "context_border": "#1565C0",
        "pole": "#F3E5F5", "pole_border": "#7B1FA2",
        "course": "#E3F2FD", "course_border": "#1565C0",
        "best_course": "#FFF8E1", "best_course_border": "#E65100",
        "concept": "#FFF3E0", "concept_border": "#E65100",
        "recommended_edge": "#D32F2F", "other_edge": "#1565C0",
    }
    fig, ax = plt.subplots(figsize=(20, 14), facecolor="white")
    ax.axis("off")
    plt.sca(ax)
    ctx_names = [c for c in [cg.country, cg.degree,
                              f"Year: {cg.semester}", cg.university] if c]
    poles = ["Visual", "Sensing", "Active", "Global"]
    ctx_n, pole_n, course_n, con_n = [], [], [], []
    for n in cg.V:
        if n == student_name:
            continue
        if n in ctx_names:
            ctx_n.append(n)
        elif n in poles:
            pole_n.append(n)
        elif any(e["to"] == n and e["from"] in poles for e in cg.E):
            course_n.append(n)
        else:
            con_n.append(n)
    spacing = 1.5 if pdf_mode else 1.3
    pos = {student_name: (0, 3.0)}
    for i, c in enumerate(ctx_n):
        pos[c] = ((i - (len(ctx_n) - 1) / 2) * spacing, 2.0)
    for i, p in enumerate(pole_n):
        pos[p] = ((i - (len(pole_n) - 1) / 2) * 0.9, 1.0)
    for i, c in enumerate(course_n):
        pos[c] = ((i - (len(course_n) - 1) / 2) * 1.4, 0.0)
    if cg.best_course and con_n:
        bx = pos.get(cg.best_course, (0, 0))[0]
        for i, con in enumerate(con_n):
            pos[con] = (bx + (i - (len(con_n) - 1) / 2) * 0.8, -1.0)
    dom = get_dominant_poles(profile)
    pdis = {
        "Visual": f"{dom['Input'][0]} ({dom['Input'][1]:.2f})",
        "Sensing": f"{dom['Perception'][0]} ({dom['Perception'][1]:.2f})",
        "Active": f"{dom['Processing'][0]} ({dom['Processing'][1]:.2f})",
        "Global": f"{dom['Understanding'][0]} ({dom['Understanding'][1]:.2f})"
    }
    nx.draw_networkx_nodes(G, pos, nodelist=[student_name], node_color=colors["student"],
                          node_size=3500, edgecolors=colors["student_border"], linewidths=2, ax=ax)
    if ctx_n:
        nx.draw_networkx_nodes(G, pos, nodelist=ctx_n, node_color=colors["context"],
                              node_size=2800, edgecolors=colors["context_border"], linewidths=2, ax=ax)
    if pole_n:
        nx.draw_networkx_nodes(G, pos, nodelist=pole_n, node_color=colors["pole"],
                              node_size=2400, edgecolors=colors["pole_border"], linewidths=2, ax=ax)
    best_n = [n for n in course_n if n == cg.best_course]
    other_n = [n for n in course_n if n != cg.best_course]
    if other_n:
        nx.draw_networkx_nodes(G, pos, nodelist=other_n, node_color=colors["course"],
                              node_size=2600, edgecolors=colors["course_border"], linewidths=2, ax=ax)
    if best_n:
        nx.draw_networkx_nodes(G, pos, nodelist=best_n, node_color=colors["best_course"],
                              node_size=3200, edgecolors=colors["best_course_border"], linewidths=3, ax=ax)
    if con_n:
        sizes = [max(1000, G.nodes[n].get("attention", 0.1) * 5000 + 500) for n in con_n]
        nx.draw_networkx_nodes(G, pos, nodelist=con_n, node_color=colors["concept"],
                              node_size=sizes, edgecolors=colors["concept_border"], linewidths=2, ax=ax)
    el = {}
    for u, v, d in G.edges(data=True):
        rec = d.get("is_recommended_path", False)
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)],
                              width=2.5 if rec else 1.5, alpha=0.8,
                              edge_color=colors["recommended_edge"] if rec else colors["other_edge"],
                              style="solid" if rec else "dashed",
                              arrows=True, arrowsize=18, arrowstyle='->', ax=ax)
        if v in course_n and "ite" in d and d["ite"] != 0 and u == cg.university:
            el[(u, v)] = f"Impact: {d['ite']:.4f}"
        elif d.get("prob", 0) > 0.05:
            el[(u, v)] = f"p={d['prob']:.2f}"
    if el:
        filtered = {k: v for k, v in el.items()
                    if k[1] == cg.best_course or k[0] == cg.best_course}
        if len(filtered) > 40:
            filtered = dict(list(filtered.items())[:40])
        if filtered:
            nx.draw_networkx_edge_labels(G, pos, filtered,
                                         font_size=10 if pdf_mode else 8,
                                         label_pos=0.5,
                                         bbox=dict(boxstyle="round,pad=0.2",
                                                   facecolor="white", alpha=0.8),
                                         ax=ax)
    labels = {}
    for n in G.nodes:
        if n == student_name:
            labels[n] = f"{student_name}\n(V:{profile['visual']:.2f}\nS:{profile['sensing']:.2f}\nG:{profile['global']:.2f})"
        elif n in ctx_n:
            labels[n] = n
        elif n in pole_n:
            labels[n] = pdis.get(n, n)
        elif n in course_n:
            iv = comparison_results.get(n, {}).get("ite", 0)
            cred = comparison_results.get(n, {}).get("credit_hours", "N/A")
            prefix = "* " if n == cg.best_course else ""
            labels[n] = f"{prefix}{n}\nImpact: {iv:.4f}\nCredits: {cred}"
        else:
            labels[n] = f"{n}\na={G.nodes[n].get('attention', 0):.2f}"
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8 if pdf_mode else 9, ax=ax)
    legend = [
        plt.Rectangle((0, 0), 1, 1, facecolor=colors["student"],
                      edgecolor=colors["student_border"], label="Student"),
        plt.Rectangle((0, 0), 1, 1, facecolor=colors["context"],
                      edgecolor=colors["context_border"], label="Context"),
        plt.Rectangle((0, 0), 1, 1, facecolor=colors["pole"],
                      edgecolor=colors["pole_border"], label="FSLSM Pole"),
        plt.Rectangle((0, 0), 1, 1, facecolor=colors["course"],
                      edgecolor=colors["course_border"], label="Course"),
        plt.Rectangle((0, 0), 1, 1, facecolor=colors["best_course"],
                      edgecolor=colors["best_course_border"], label="Recommended Course"),
        plt.Rectangle((0, 0), 1, 1, facecolor=colors["concept"],
                      edgecolor=colors["concept_border"], label="Concept"),
        plt.Line2D([0], [0], color=colors["recommended_edge"], lw=2, label="Recommended Path"),
        plt.Line2D([0], [0], color=colors["other_edge"], lw=2, linestyle='dashed', label="Other Paths")
    ]
    ax.legend(handles=legend, loc='upper left', bbox_to_anchor=(1, 1),
             fontsize=9 if pdf_mode else 10)
    ax.set_title(f"{title}\n(Solid = Recommended | Dashed = Other | Node size = Attention)",
                 fontsize=12 if pdf_mode else 14, pad=20)
    plt.tight_layout()
    if save_files:
        plt.savefig(f"{filename_base}.png", dpi=300, bbox_inches="tight", facecolor="white")
    return fig
