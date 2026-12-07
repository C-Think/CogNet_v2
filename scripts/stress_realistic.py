"""Stress test with an AI-syllabus-sized graph (35 topics, long names) -> app figures + 8-9 page PDF."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_pipeline.py")).read().split("store = InMemoryGraphStore()")[0])
from cognet.graph.store import InMemoryGraphStore, enrich_course_graph, triples_table
from cognet.viz_graph import draw_graphrag, draw_cognitive_graph, draw_multi_course_overlay
profile = {'visual':.091,'sensing':.136,'active':.091,'global':.045,'verbal':.909,'intuitive':.864,'reflective':.909,'sequential':.955}
topics = ["Advanced deep learning techniques","Advanced deep learning models","Real-world applications of deep learning","Introduction to deep learning",
 "Artificial neural networks: perceptron and multi-layer perceptron","Artificial neural networks: backpropagation, optimisation, and implementation",
 "Convolutional neural networks","Recurrent neural networks","Transformers","Self-attention","Cross attention","Generative models","Autoencoders","VAEs","GANs",
 "Diffusion models","Reinforcement learning","Q-learning","Epsilon-greedy policy","Mitigating biases in data and deep models","Object detection","Semantic segmentation",
 "Computer vision","Transfer learning","Machine translation","Sequence modelling","LSTM","GRU","ResNet","Inception","VGG","Dense networks","Search algorithms","Knowledge representation","Planning"]
txt = "\n".join(f"Week {i//3+1}: {t}. " + ("Lab: implement in Python. " if i%4==0 else "") + ("Figures and diagrams of architectures. " if i%5==0 else "") for i,t in enumerate(topics))
txt += "\nAssessment: quizzes, assignments, midterm, final exam, project."
S = InMemoryGraphStore()
S.add_triples([("Artificial Intelligence","Course","COVERS",t,"Topic") for t in topics], source="AI")
print("keyword triples added:", enrich_course_graph(S, "Artificial Intelligence", [txt]))
cf = {"Artificial Intelligence": {"C_vis":.35,"C_prac":.55,"C_struct":.65,"credit_hours":"3+0","source_url":"https://nust.edu.pk/ai.pdf"},
      "Computer Networks": {"C_vis":.2,"C_prac":.5,"C_struct":.7,"credit_hours":"3+1","source_url":"https://nbc.nust.edu.pk/plan"},
      "Data Science": {"C_vis":.2,"C_prac":.5,"C_struct":.7,"credit_hours":"3+1","source_url":"https://nbc.nust.edu.pk/plan"}}
bc, res, exp, df = get_comparative_analysis(profile, cf, LLM(), "Pakistan", "NUST", prior_gpa=3.0, graph_store=S)
cg = generate_comparative_cognitive_graph("Student", profile, list(cf), cf, res, bc, "Pakistan", "BS Computer Science", "2026", "NUST", n_steps=3, llm=None, graph_store=S)
out = "/tmp/claude-0/s/836077526125/scratchpad/stress"; os.makedirs(out, exist_ok=True)
draw_graphrag(S, "Artificial Intelligence", profile).savefig(out+"/grag.png", dpi=80, bbox_inches="tight")
draw_cognitive_graph(cg, res, profile).savefig(out+"/cog.png", dpi=80, bbox_inches="tight")
draw_multi_course_overlay(profile, cf, res, "Student", bc).savefig(out+"/overlay.png", dpi=80, bbox_inches="tight")
sf = draw_multi_course_overlay(profile, cf, res, "Student", bc)
from cognet.report import generate_pdf_report
buf = generate_pdf_report(profile, res, exp, cg, sf, "Student", "Pakistan", "BS Computer Science", 2026, "NUST", list(cf), cf, graph_store=S)
open(out+"/report.pdf","wb").write(buf.getvalue()); print("best", bc, res[bc]['basis'], "pdf", len(buf.getvalue()))
print({c:(round(r['fit_score'],3), round(r['ite'],4)) for c,r in res.items()})
