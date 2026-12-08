import json
from agents import Orchestrator, Tools, VectorStore
from data import DOCS, make_db

orch = Orchestrator(Tools(VectorStore(DOCS), make_db()))
for q in ["What is the SLA for a Priority 1 incident and when do we escalate?",
          "Which region had the most revenue?",
          "How many tickets do we have by priority?",
          "Revenue grew from 120 to 150, what percent growth is that?"]:
    r = orch.run(q)
    print(json.dumps({k: r[k] for k in ("question", "answer", "grounded")}, indent=1))
print("metrics:", orch.meter.summary())
