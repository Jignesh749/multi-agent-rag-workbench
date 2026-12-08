"""Synthetic enterprise data: policy documents (unstructured) + sales/tickets tables (structured)."""
import random
import sqlite3

DOCS = {
    "policy-refunds": "Refunds are issued within 14 days of an approved return; enterprise contracts follow the signed SLA.",
    "policy-sla": "Priority 1 incidents get a first response within 1 hour and resolution target of 4 hours, 24/7.",
    "policy-escalation": "Escalate to the duty manager when a Priority 1 incident misses its 4 hour resolution target.",
    "faq-billing": "Invoices are generated on the first business day of each month and payable within 30 days.",
    "faq-data": "Customer data is stored in the Canada region and encrypted at rest and in transit.",
}


def make_db(seed=7):
    rnd = random.Random(seed)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE sales(quarter TEXT, region TEXT, revenue REAL)")
    db.execute("CREATE TABLE tickets(id INTEGER, priority TEXT, hours_to_resolve REAL)")
    for q in ["2026Q1", "2026Q2", "2026Q3"]:
        for r in ["ON", "QC", "BC", "AB"]:
            db.execute("INSERT INTO sales VALUES (?,?,?)", (q, r, round(rnd.uniform(80, 200), 1)))
    for i in range(60):
        db.execute("INSERT INTO tickets VALUES (?,?,?)",
                   (i, rnd.choice(["P1", "P2", "P2", "P3", "P3", "P3"]), round(rnd.uniform(0.5, 30), 1)))
    return db
