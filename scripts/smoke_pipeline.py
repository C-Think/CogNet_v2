"""Offline smoke test of analysis -> cognitive graph -> drawings -> PDF with stubbed Streamlit/LangChain.
   python scripts/smoke_pipeline.py"""
import sys, types, os
from unittest.mock import MagicMock
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib; matplotlib.use("Agg")

class ST(types.ModuleType):
    session_state = {}
    def cache_resource(self, *a, **k):
        if a and callable(a[0]): return a[0]
        return lambda f: f
    cache_data = cache_resource
    def stop(self): raise RuntimeError("st.stop called")
    secrets = {}
    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [MagicMock() for _ in range(n)]
    def __getattr__(self, n): return MagicMock()
sys.modules['streamlit'] = ST('streamlit')
for name in ['langchain_openai','langchain_community','langchain_community.document_loaders',
             'langchain_community.vectorstores','langchain_text_splitters','langchain_core',
             'langchain_core.prompts','langchain_core.messages','langchain_core.output_parsers','ddgs']:
    sys.modules[name] = MagicMock()
if 'tenacity' not in sys.modules:
    try: import tenacity
    except ImportError:
        t = types.ModuleType('tenacity'); t.retry=lambda **k:(lambda f:f); t.stop_after_attempt=lambda n:None; t.wait_exponential=lambda **k:None; sys.modules['tenacity']=t

class Pipe:
    def __or__(self, o): return self
    def invoke(self, *a, **k): raise RuntimeError("no llm in test")
sys.modules['langchain_core.prompts'].ChatPromptTemplate.from_messages = lambda m: Pipe()
sys.modules['langchain_core.messages'].SystemMessage = lambda content: content
sys.modules['langchain_core.messages'].HumanMessage = lambda content: content
class LLM:
    def invoke(self, *a, **k): raise RuntimeError("no llm")
    def __ror__(self, o): return Pipe()

from cognet.causal.analysis import get_comparative_analysis
from cognet.reasoning import generate_comparative_cognitive_graph
from cognet.viz import visualize_multi_course_graph
from cognet.report import generate_pdf_report
from cognet.graph.store import InMemoryGraphStore
import cognet.causal.analysis as an
an.safe_llm_call = lambda chain, d: (_ for _ in ()).throw(RuntimeError("no llm"))

profile = {'visual':.85,'sensing':.4,'active':.6,'global':.5,'verbal':.15,'intuitive':.6,'reflective':.4,'sequential':.5}
cf = {"Artificial Intelligence": {"C_vis":.8,"C_prac":.3,"C_struct":.5,"credit_hours":"3+0","source_url":"https://x.edu.pk/ai.pdf","no_signal":True},
      "Computer Networks": {"C_vis":.4,"C_prac":.7,"C_struct":.8,"credit_hours":"3+1","source_url":"Semantic estimation (no content found)"},
      "Data Science": {"C_vis":.6,"C_prac":.5,"C_struct":.6,"credit_hours":"3+1","source_url":"Fallback"}}
bc, res, exp, df = get_comparative_analysis(profile, cf, LLM(), "Pakistan", None, prior_gpa=3.2)
print("BEST:", bc, "| basis:", res[bc]['basis'], "| distinguishable:", res[bc]['distinguishable'])
for c,d in res.items(): print(f"  {c}: impact {d['ite']:+.4f} CI [{d['ite_ci'][0]:+.4f},{d['ite_ci'][1]:+.4f}] grade {d['predicted_grade']:.3f} fit {d['fit_score']:.3f}")
print("EXPLANATION:", exp[:400])
store = InMemoryGraphStore()
store.add_triples([(bc,"Course","COVERS","Core Topic A","Topic"),(bc,"Course","COVERS","Core Topic B","Topic"),
  ("Core Topic A","Topic","DELIVERED_VIA","diagram","Modality"),("Core Topic B","Topic","DELIVERED_VIA","lab","Modality"),
  ("Core Topic A","Topic","PREREQUISITE_OF","Core Topic B","Topic")])
cg = generate_comparative_cognitive_graph("Student", profile, list(cf), cf, res, bc, "Pakistan", "BS Computer Science", "2026", None, n_steps=3, llm=None, graph_store=store)
print("graph nodes:", len(cg.V), "concepts:", [v for v in cg.V if v in ("Core Topic A","Core Topic B")] or cg.V[-4:])
print("trace tail:", cg.reasoning_trace[-2][:120])
cg2 = generate_comparative_cognitive_graph("Student", profile, list(cf), cf, res, bc, "Pakistan", "BS Computer Science", "2026", None, n_steps=3, llm=None, graph_store=store)
print("deterministic:", cg.a == cg2.a)
f1 = visualize_multi_course_graph(profile, cf, res, "Student", "Pakistan", None)
from cognet.viz_graph import draw_cognitive_graph, draw_graphrag
f2 = draw_cognitive_graph(cg, res, profile, "t")
f3 = draw_graphrag(store, bc, profile)
print("graph figs:", f2 is not None, f3 is not None)
if os.environ.get("SAVE_FIGS"): f1.savefig(os.environ["SAVE_FIGS"]+"/overlay.png", dpi=110); f2.savefig(os.environ["SAVE_FIGS"]+"/cog.png", dpi=110)
buf = generate_pdf_report(profile, res, exp, cg, f1, "Student", "Pakistan", "BS Computer Science", 2026, "", list(cf), cf)
print("pdf bytes:", len(buf.getvalue() if hasattr(buf,'getvalue') else buf))
