"""Bounded LangGraph with separate order and retrieval paths."""

import asyncio
import hashlib
import json
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .contracts import ORDER, ROOT, Answer, Passage, Question, validate_choice
from .provider import InvalidOutput
from .search import CORPUS

PROMPTS = json.loads((ROOT / "prompts.json").read_text(encoding="utf-8"))


class State(TypedDict, total=False):
    owner: str
    question: Question
    version: str
    history: list
    passages: list[Passage]
    response: Answer


def fallback(version, status="abstained", tokens=0):
    return Answer(
        status=status,
        answer="I could not verify that answer. Please ask a support agent.",
        prompt_version=version,
        tokens=tokens,
    )


class Agent:
    def __init__(self, index, store, provider):
        self.index = index
        self.store = store
        self.provider = provider
        graph = StateGraph(State)
        graph.add_node("retrieve", self.retrieve)
        graph.add_node("ground", self.ground)
        graph.add_node("order_tool", self.order_tool)
        graph.add_conditional_edges(
            START,
            lambda s: "order_tool" if ORDER.search(s["question"].text) else "retrieve",
            ["order_tool", "retrieve"],
        )
        graph.add_edge("retrieve", "ground")
        graph.add_edge("ground", END)
        graph.add_edge("order_tool", END)
        self.flow = graph.compile()

    async def retrieve(self, s):
        q = s["question"]
        history = await asyncio.to_thread(self.store.history, s["owner"], q.session)
        query = q.text
        if history and re.search(r"\b(it|that|those|they|them)\b", query, re.IGNORECASE):
            query = history[0]["question"] + " " + query
        return {"history": history, "passages": await asyncio.to_thread(self.index.search, query)}

    async def ground(self, s):
        version = s["version"]
        passages = s["passages"]
        if not passages or passages[0].score < 0.22:
            return {"response": fallback(version)}
        payload = {
            "question": s["question"].text,
            "previous": s["history"],
            "policies": [{"id": p.id, "text": p.text} for p in passages],
        }
        cache = self.store.redis
        fingerprint = json.dumps(
            [
                CORPUS,
                PROMPTS[version],
                self.provider.backend,
                self.provider.model,
                s["owner"],
                payload,
            ],
            sort_keys=True,
        )
        key = "relay:quote:" + hashlib.sha256(fingerprint.encode()).hexdigest()
        hit = await asyncio.to_thread(cache.get, key) if cache is not None else None
        if hit:
            from .contracts import Choice

            choice = Choice.model_validate_json(hit)
            tokens = 0
        else:
            choice, tokens = await self.provider.select(PROMPTS[version], payload)
        passage = validate_choice(choice, passages)
        if not passage:
            return {"response": fallback(version, tokens=tokens)}
        if cache is not None and not hit:
            await asyncio.to_thread(cache.setex, key, 300, choice.model_dump_json())
        q = s["question"]
        await asyncio.to_thread(
            self.store.remember, s["owner"], q.session, {"question": q.text, "source": passage.id}
        )
        return {
            "response": Answer(
                status="answered",
                answer=passage.text,
                source=passage,
                prompt_version=version,
                tokens=tokens,
                cached=bool(hit),
            )
        }

    async def order_tool(self, s):
        version = s["version"]
        q = s["question"]
        name, oid, tokens = await self.provider.plan(q.text)
        deny = {"response": fallback(version, "blocked", tokens)}
        if (
            name not in {"lookup_order", "check_return"}
            or oid != ORDER.search(q.text).group().upper()
        ):
            return deny
        row = await asyncio.to_thread(self.store.order, s["owner"], oid)
        if not row:
            return deny
        days = row["days"]
        answer = f"{oid} · {row['product']} · {row['status']}"
        if days is not None:
            answer += f" {days} days ago"
        eligible = None
        if name == "check_return":
            if row["status"] == "delivered" and 0 <= days <= 30:
                eligible = oid
                answer += ". Within the return window. An agent must verify the item is unused and in its original packaging."
            else:
                answer += ". Outside the current return window. Contact support for help."
        return {
            "response": Answer(
                status="order",
                answer=answer,
                tool=name,
                eligible_order=eligible,
                prompt_version=version,
                tokens=tokens,
            )
        }

    async def run(self, owner, q: Question, version="v1"):
        try:
            result = await self.flow.ainvoke({"owner": owner, "question": q, "version": version})
            return result["response"]
        except InvalidOutput:
            return fallback(version, "blocked")
