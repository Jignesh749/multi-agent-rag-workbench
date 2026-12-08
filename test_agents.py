import pytest
from agents import Orchestrator, Tools, VectorStore, RuleLLM
from data import DOCS, make_db


def orch():
    return Orchestrator(Tools(VectorStore(DOCS), make_db()))


def test_docs_question_is_grounded_with_citation():
    r = orch().run("What is the SLA for a Priority 1 incident?")
    assert r["grounded"] and "[policy-sla]" in r["answer"]


def test_sql_route_and_read_only_guard():
    o = orch()
    r = o.run("Which region had the most revenue?")
    assert "region=" in r["answer"] and r["grounded"]
    with pytest.raises(ValueError):
        o.tools.sql("DROP TABLE sales")


def test_calculator_rejects_code():
    with pytest.raises(ValueError):
        orch().tools.calc("__import__('os')")


def test_critic_rejects_uncited_answer_and_retries():
    class Lazy(RuleLLM):
        def answer(self, q, ev):
            return "Trust me."
    o = Orchestrator(Tools(VectorStore(DOCS), make_db()), llm=Lazy(), max_retries=1)
    r = o.run("What is the refund policy?")
    assert not r["grounded"]
    assert sum(1 for t in r["trace"] if t["agent"] == "critic") == 2


def test_metrics_reported():
    m = orch().run("How many tickets do we have by priority?")["metrics"]
    assert m["llm_calls"] >= 3 and m["tokens_per_sec"] > 0 and m["cost_per_request_usd"] > 0
