import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cognet.graph.store import InMemoryGraphStore, graph_features, graph_retrieve, rank_topics
from cognet.dataprep import load_and_clean, canonicalize_universities
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "CogNet_Advisory_Data.csv")


def _store():
    s = InMemoryGraphStore()
    s.add_triples([("CG", "Course", "COVERS", "Rendering", "Topic"), ("CG", "Course", "COVERS", "Shaders", "Topic"),
                   ("Rendering", "Topic", "DELIVERED_VIA", "visualization", "Modality"),
                   ("Shaders", "Topic", "DELIVERED_VIA", "lab", "Modality"),
                   ("Shaders", "Topic", "PREREQUISITE_OF", "Rendering", "Topic"),
                   ("CG", "Course", "ASSESSED_BY", "project", "Assessment")])
    return s


def test_graph_features_and_provenance():
    f = graph_features(_store(), "CG")
    assert f["n_topics"] == 2 and f["C_vis"] == 0.5 and f["C_struct"] == 1.0
    assert f["evidence"]["C_prac"] == ["shaders"]


def test_profile_changes_topic_order():
    s = _store()
    assert rank_topics(s, "CG", {"visual": .9, "sensing": .1, "global": .1})[0] == "rendering"
    assert rank_topics(s, "CG", {"visual": .1, "sensing": .9, "global": .1})[0] == "shaders"


def test_retrieval_returns_facts():
    assert any("COVERS" in x for x in graph_retrieve(_store(), "CG", {"visual": .5, "sensing": .5}))


def test_university_variants_merge():
    s, _ = canonicalize_universities(pd.Series(["Institute of Business Management", "institute of business management",
                                                "Institute Of Business Management", "IBA Karachi"]))
    assert s.nunique() == 2


def test_dataset_cleaning(tmp_path):
    """Loader cleaning on a deliberately messy copy of the data: a stray header row mid-file is dropped and
    spelling variants of one university map to one canonical name. (The shipped dataset is already clean,
    so the old test that expected header rows in it no longer applied.)"""
    import pandas as pd
    d = pd.read_csv(DATA).head(40)
    d.loc[3, "University"] = "national university of sciences & technology "
    d.loc[5, "University"] = "Natl University of Sciences and Technology"
    hdr = pd.DataFrame([d.columns.tolist()], columns=d.columns)
    messy = tmp_path / "messy.csv"
    pd.concat([d.iloc[:20], hdr, d.iloc[20:]], ignore_index=True).to_csv(messy, index=False)
    df, diag = load_and_clean(str(messy))
    assert diag["header_rows_dropped"] == 1 and len(df) == 40
    assert df["university_canon"].nunique() < df["University"].nunique()
    full, _ = load_and_clean(DATA)                       # the shipped dataset loads completely
    assert len(full) == len(pd.read_csv(DATA))


def test_attention_is_a_distribution_and_follows_profile():
    from cognet.graph.store import graph_attention
    s = _store()
    vis = graph_attention(s, "CG", {"visual": .9, "sensing": .1, "active": .5, "global": .5})
    hands = graph_attention(s, "CG", {"visual": .1, "sensing": .9, "active": .5, "global": .5})
    assert abs(sum(vis["attention"].values()) - 1) < 1e-9
    assert vis["attention"]["visualization"] > hands["attention"]["visualization"]
    assert hands["attention"]["lab"] > vis["attention"]["lab"]
    out = {}
    for h, r, t in vis["edges"]:
        out.setdefault(h, 0.0); out[h] += vis["edge_prob"][(h, r, t)]
    assert all(v <= 1.0 + 1e-9 for v in out.values())          # outgoing probabilities never exceed 1


def test_visual_specs_and_html():
    import json, re
    from cognet.viz_graph import graphrag_spec, render_html, render_static
    prof = {"visual": .8, "sensing": .3, "active": .5, "global": .5}
    spec = graphrag_spec(_store(), "CG", prof)
    assert spec and any(p["title"].startswith("Features computed") for p in spec["panels"])
    html = render_html(spec)
    nodes = json.loads(re.search(r"new vis.DataSet\((\[.*?\])\);", html, re.S).group(1))
    assert len(nodes) >= 6 and all("title" in n for n in nodes)
    fig = render_static(spec, "t"); assert fig is not None


def test_ring_angles_never_touch():
    from cognet.viz_graph import spread_angles
    out = spread_angles([10, 12, 14, 200, 201, 355], 15.0)
    s = sorted(a % 360 for a in out)
    gaps = [(s[(i + 1) % len(s)] - s[i]) % 360 for i in range(len(s))]
    assert min(gaps) >= 14.9


def test_overlay_and_graphrag_render_without_overlap_of_nodes():
    import itertools, math
    from cognet.viz_graph import overlay_spec, graphrag_spec, render_static, _radius
    prof = {"visual": .8, "sensing": .3, "active": .5, "global": .5}
    cf = {"A": {"C_vis": .8, "C_prac": .3, "C_struct": .5}, "B": {"C_vis": .4, "C_prac": .7, "C_struct": .8}}
    res = {c: {"ite": 0.01, "ite_ci": (-0.01, 0.02), "predicted_grade": 0.64, "source_type": "semantic", "basis": "fslsm_fit"} for c in cf}
    for spec in (overlay_spec(prof, cf, res, "S", "A"), graphrag_spec(_store(), "CG", prof)):
        amax = max([n["attention"] for n in spec["nodes"] if n["type"] != "student"] + [1e-9])
        r = {n["id"]: _radius(n, amax) for n in spec["nodes"]}
        for a, b in itertools.combinations([n["id"] for n in spec["nodes"] if n["id"] in spec["pos"]], 2):
            (x1, y1), (x2, y2) = spec["pos"][a], spec["pos"][b]
            assert math.hypot(x1 - x2, y1 - y2) > r[a] + r[b], (a, b)
        assert render_static(spec, "t") is not None


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
