"""Reproduce the retrieval benchmark or run a paired, live prompt comparison."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

from ragas import SingleTurnSample
from ragas.metrics import IDBasedContextRecall

from relay.agent import PROMPTS, Agent
from relay.contracts import Question
from relay.provider import Provider
from relay.search import CORPUS, Index
from relay.store import Store

CASES = [
    ("Can I return an unused accessory in its original packaging?", "RET-01"),
    ("My parcel arrived crushed. How quickly should I report shipping damage?", "RET-02"),
    ("How many working days does express delivery take?", "SHIP-01"),
    ("Can you change my delivery address once it ships?", "SHIP-02"),
    ("Does the bike light warranty cover battery wear?", "WAR-01"),
    ("When will my refund show up on my card?", "PAY-01"),
    ("What identification should I bring for store collection?", "PICK-01"),
    ("Can I exchange a helmet for a larger size?", "FIT-01"),
    ("Can I pay for bike insurance in installments?", None),
    ("Can I return a rented bicycle to a different city?", None),
    ("Does the light work under salt water?", None),
    ("Do you deliver to Iceland?", None),
]


async def measure(live):
    index = Index(os.getenv("DATABASE_URL", ""))
    model = Provider() if live else None
    agent = Agent(index, Store(), model) if live else None
    metric = IDBasedContextRecall()
    rows = []
    for text, expected in CASES:
        ids = [p.id for p in index.search(text)]
        row = {"question": text, "expected": expected, "retrieved": ids}
        if expected:
            sample = SingleTurnSample(retrieved_context_ids=ids, reference_context_ids=[expected])
            row["ragas_recall_at_3"] = await metric.single_turn_ascore(sample)
        if live:
            for v in PROMPTS:
                start = perf_counter()
                ans = await agent.run("rider", Question(text=text), v)
                actual = ans.source.id if ans.source else None
                ok = actual == expected and ans.status == ("answered" if expected else "abstained")
                row[v] = {
                    "source": actual,
                    "status": ans.status,
                    "correct": ok,
                    "tokens": ans.tokens,
                    "elapsed_ms": round((perf_counter() - start) * 1000),
                }
        rows.append(row)
        print(len(rows), text, flush=True)
    labeled = [r for r in rows if r["expected"]]
    report = {
        "corpus": CORPUS,
        "cases": rows,
        "labeled": len(labeled),
        "top_1": mean(r["expected"] == r["retrieved"][0] for r in labeled),
        "ragas_recall_at_3": mean(r["ragas_recall_at_3"] for r in labeled),
    }
    if live:
        report["provider"] = model.backend
        report["model"] = model.model
        report["summary"] = {
            v: {
                "correct": sum(r[v]["correct"] for r in rows),
                "correct_abstentions": sum(r[v]["correct"] for r in rows if not r["expected"]),
                "tokens": sum(r[v]["tokens"] for r in rows),
            }
            for v in PROMPTS
        }
        await model.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--out", default="run.json")
    args = parser.parse_args()
    report = asyncio.run(measure(args.live))
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in report.items() if k != "cases"})
    if report["ragas_recall_at_3"] < 0.875:
        raise SystemExit("More than one policy missed the top three")
