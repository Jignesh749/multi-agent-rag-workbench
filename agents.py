"""Multi-agent enterprise assistant over structured + unstructured data.

Planner -> ReAct worker (tools: vector search over documents, SQL over a table,
calculator) -> Critic (self-reflection: checks grounding/citations, asks for one
retry) -> final answer with citations. Every LLM call is metered for
tokens/sec, latency and cost-per-request.

The LLM is pluggable: `RuleLLM` is a deterministic offline stand-in used in tests
and demos; `OpenAILLM` calls a real chat model when OPENAI_API_KEY is set.
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field


# ------------------------------------------------------------------ metering
@dataclass
class Meter:
    price_in: float = 0.15 / 1e6   # $ per input token (example rate)
    price_out: float = 0.60 / 1e6  # $ per output token
    calls: list = field(default_factory=list)

    def record(self, agent, tok_in, tok_out, seconds):
        self.calls.append({"agent": agent, "in": tok_in, "out": tok_out, "sec": seconds})

    def summary(self):
        tin = sum(c["in"] for c in self.calls)
        tout = sum(c["out"] for c in self.calls)
        sec = sum(c["sec"] for c in self.calls) or 1e-9
        return {"llm_calls": len(self.calls), "tokens_in": tin, "tokens_out": tout,
                "tokens_per_sec": round(tout / sec, 1),
                "cost_per_request_usd": round(tin * self.price_in + tout * self.price_out, 6)}


def ntok(text: str) -> int:
    return max(1, len(text) // 4)


# ---------------------------------------------------------------- vector store
class VectorStore:
    """Tiny TF-IDF cosine store (swap for FAISS / Vertex AI Vector Search in prod)."""

    def __init__(self, docs: dict[str, str]):
        self.ids = list(docs)
        self.texts = [docs[i] for i in self.ids]
        toks = [self._tok(t) for t in self.texts]
        df = Counter(w for t in toks for w in set(t))
        n = len(toks)
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        self.vecs = [self._vec(t) for t in toks]

    @staticmethod
    def _tok(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    def _vec(self, toks):
        tf = Counter(toks)
        v = {w: c * self.idf.get(w, 0) for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1
        return {w: x / norm for w, x in v.items()}

    def search(self, query, k=2):
        q = self._vec(self._tok(query))
        scored = [(sum(q.get(w, 0) * x for w, x in v.items()), i) for i, v in zip(self.ids, self.vecs)]
        scored.sort(reverse=True)
        return [(i, self.texts[self.ids.index(i)], round(s, 3)) for s, i in scored[:k] if s > 0]


# ---------------------------------------------------------------------- tools
class Tools:
    def __init__(self, store: VectorStore, db: sqlite3.Connection):
        self.store, self.db = store, db

    def search_docs(self, query):
        return [{"id": i, "text": t, "score": s} for i, t, s in self.store.search(query)]

    def sql(self, query):
        if not re.match(r"^\s*select\b", query, re.I):
            raise ValueError("read-only: only SELECT is allowed")
        cur = self.db.execute(query)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def calc(self, expr):
        if not re.fullmatch(r"[0-9.+\-*/() ]+", expr):
            raise ValueError("calculator accepts arithmetic only")
        return eval(expr, {"__builtins__": {}})  # noqa: S307 - whitelisted characters


# ------------------------------------------------------------------- LLMs
class RuleLLM:
    """Deterministic stand-in for an LLM so the pipeline runs offline and in CI."""

    def plan(self, question):
        q = question.lower()
        steps = []
        if any(w in q for w in ["revenue", "tickets", "how many", "total", "average", "region"]):
            steps.append("sql")
        if any(w in q for w in ["policy", "sla", "refund", "why", "how do", "process", "escalat"]):
            steps.append("docs")
        if ("%" in q or "percent" in q or "growth" in q) and len(re.findall(r"\d+", q)) >= 2:
            steps = [s for s in steps if s != "sql"] + ["calc"]
        return steps or ["docs"]

    def write_sql(self, question):
        q = question.lower()
        if "region" in q and "revenue" in q:
            return "SELECT region, SUM(revenue) AS revenue FROM sales GROUP BY region ORDER BY revenue DESC"
        if "tickets" in q:
            return "SELECT priority, COUNT(*) AS tickets FROM tickets GROUP BY priority ORDER BY tickets DESC"
        return "SELECT quarter, SUM(revenue) AS revenue FROM sales GROUP BY quarter ORDER BY quarter"

    def answer(self, question, evidence):
        parts = []
        for e in evidence:
            if e["tool"] == "docs" and e["result"]:
                best = e["result"][0]["score"]
                for d in e["result"]:
                    if d["score"] >= 0.5 * best:
                        parts.append(f"{d['text']} [{d['id']}]")
            if e["tool"] == "sql" and e["result"]:
                rows = "; ".join(", ".join(f"{k}={round(v, 1) if isinstance(v, float) else v}" for k, v in r.items()) for r in e["result"][:4])
                parts.append(f"Data: {rows} [sql]")
            if e["tool"] == "calc":
                parts.append(f"Computed: {e['result']} [calc]")
        return " ".join(parts) or "I could not find this in the available sources."

    def critique(self, question, answer, evidence):
        cited = re.findall(r"\[([^\]]+)\]", answer)
        if not cited:
            return {"ok": False, "reason": "no citations"}
        known = {e["id"] for ev in evidence if ev["tool"] == "docs" for e in ev["result"]} | {"sql", "calc"}
        bad = [c for c in cited if c not in known]
        return {"ok": not bad, "reason": f"unknown citations {bad}" if bad else "grounded"}


class OpenAILLM(RuleLLM):  # pragma: no cover - needs network + key
    def __init__(self, model="gpt-4o-mini"):
        from openai import OpenAI
        self.client, self.model = OpenAI(), model

    def answer(self, question, evidence):
        msg = [{"role": "system", "content": "Answer only from the evidence. Cite ids in [brackets]."},
               {"role": "user", "content": json.dumps({"question": question, "evidence": evidence})}]
        r = self.client.chat.completions.create(model=self.model, messages=msg, temperature=0)
        return r.choices[0].message.content


# --------------------------------------------------------------- orchestrator
class Orchestrator:
    def __init__(self, tools: Tools, llm=None, meter: Meter | None = None, max_retries=1):
        self.tools, self.llm = tools, llm or RuleLLM()
        self.meter, self.max_retries = meter or Meter(), max_retries

    def _timed(self, agent, fn, prompt, *a):
        t0 = time.perf_counter()
        out = fn(*a)
        self.meter.record(agent, ntok(prompt), ntok(json.dumps(out, default=str)), time.perf_counter() - t0 + 1e-4)
        return out

    def run(self, question):
        trace = []
        plan = self._timed("planner", self.llm.plan, question, question)
        trace.append({"agent": "planner", "plan": plan})
        evidence = []
        for step in plan:  # ReAct-style: act, observe, continue
            if step == "docs":
                obs = self.tools.search_docs(question)
            elif step == "sql":
                q = self._timed("sql_writer", self.llm.write_sql, question, question)
                obs = self.tools.sql(q)
                trace.append({"agent": "worker", "action": "sql", "query": q})
            else:
                nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", question)]
                obs = self.tools.calc(f"({nums[1]} - {nums[0]}) / {nums[0]} * 100") if len(nums) >= 2 else None
            evidence.append({"tool": step, "result": obs})
            trace.append({"agent": "worker", "observe": step, "n": len(obs) if isinstance(obs, list) else 1})
        answer, verdict = None, None
        for attempt in range(self.max_retries + 1):
            answer = self._timed("writer", self.llm.answer, question, question, evidence)
            verdict = self._timed("critic", self.llm.critique, answer, question, answer, evidence)
            trace.append({"agent": "critic", "attempt": attempt, **verdict})
            if verdict["ok"]:
                break
        return {"question": question, "answer": answer, "grounded": verdict["ok"],
                "trace": trace, "metrics": self.meter.summary()}
