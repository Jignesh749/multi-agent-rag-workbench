# multi-agent-rag-workbench

A small **multi-agent assistant over structured and unstructured enterprise data**, built to
show the moving parts of a production GenAI solution without hiding them behind a framework.

```
question ─▶ Planner ─▶ ReAct worker ──▶ tools: vector search (docs) · read-only SQL (tables) · calculator
                          │  act → observe → continue
                          ▼
                       Writer ─▶ Critic (self-reflection: are all claims cited and grounded?)
                          ▲          │ no → one retry
                          └──────────┘
                                     ▼
                     answer + citations + trace + metrics (tokens/sec, cost per request)
```

## What it covers

- **Hierarchical delegation**: a planner routes each question to the right tools (documents, SQL, calculator).
- **ReAct loop**: the worker acts, observes tool output and passes evidence on.
- **Self-reflection**: a critic agent rejects answers without valid citations and triggers a retry.
- **RAG over unstructured data**: TF-IDF vector store (swap in FAISS or Vertex AI Vector Search).
- **Structured data**: read-only SQL tool with a guard that blocks anything but `SELECT`.
- **Safety**: the calculator only accepts arithmetic; SQL is read-only.
- **LLM-native metrics**: every model call is metered for tokens, tokens/sec and cost per request.
- **Pluggable LLM**: `RuleLLM` is a deterministic offline stand-in for tests and CI; `OpenAILLM`
  calls a real chat model when `OPENAI_API_KEY` is set. (Offline tokens/sec numbers are not meaningful;
  they are for real model calls.)

## Run

```bash
python demo.py      # four example questions: policy, revenue by region, tickets by priority, growth %
pytest -q           # 5 tests: grounding, SQL guard, calculator guard, critic retry, metrics
```

Sample answer: *"Escalate to the duty manager when a Priority 1 incident misses its 4 hour resolution
target. [policy-escalation] Priority 1 incidents get a first response within 1 hour ... [policy-sla]"*

All data is synthetic (`data.py`). MIT licensed.
