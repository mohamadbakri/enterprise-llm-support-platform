"""Two transports, one typed contract. Never fall back to a different provider."""

import json
import os

import httpx
from openai import AsyncOpenAI
from pydantic import ValidationError

from .contracts import Choice, OrderRef

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": OrderRef.model_json_schema(),
            "strict": True,
        },
    }
    for name, description in (
        ("lookup_order", "Read the shipping or delivery status of one order."),
        ("check_return", "Check if a delivered order is within the return window. Read only."),
    )
]


class InvalidOutput(Exception):
    pass


class Provider:
    def __init__(self, backend=None, model=None):
        self.backend = backend or os.getenv("PROVIDER", "ollama")
        if self.backend not in ("ollama", "openai"):
            raise ValueError("Use ollama or openai")
        self.model = (
            model
            or os.getenv("MODEL")
            or ("qwen2.5:1.5b" if self.backend == "ollama" else "gpt-4.1-mini")
        )
        self.endpoint = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
        self.client = AsyncOpenAI(max_retries=1, timeout=50) if self.backend == "openai" else None

    async def close(self):
        if self.client:
            await self.client.close()

    async def call(self, system, payload, tool=False):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload)},
        ]
        if self.client:
            options = (
                {"tools": TOOLS, "tool_choice": "required", "parallel_tool_calls": False}
                if tool
                else {
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "policy_choice",
                            "strict": True,
                            "schema": Choice.model_json_schema(),
                        },
                    }
                }
            )
            out = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
                max_completion_tokens=220,
                **options,
            )
            if not out.choices:
                raise InvalidOutput
            return out.choices[0].message.model_dump(), out.usage.total_tokens if out.usage else 0
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": 220, "num_ctx": 4096},
        }
        if tool:
            body["tools"] = TOOLS
        else:
            body["format"] = Choice.model_json_schema()
        async with httpx.AsyncClient(timeout=100, trust_env=False) as client:
            result = await client.post(self.endpoint, json=body)
            result.raise_for_status()
            raw = result.json()
        if "message" not in raw:
            raise InvalidOutput
        return raw["message"], raw.get("eval_count", 0) + raw.get("prompt_eval_count", 0)

    async def select(self, prompt, data):
        msg, tokens = await self.call(prompt, data)
        try:
            return Choice.model_validate_json(msg["content"]), tokens
        except (ValidationError, TypeError, KeyError) as e:
            raise InvalidOutput from e

    async def plan(self, text):
        msg, tokens = await self.call(
            "Use exactly one provided tool with the literal order ID in the question. "
            "Use check_return for return and refund questions. Never approve a request.",
            {"question": text},
            tool=True,
        )
        try:
            calls = msg["tool_calls"]
            if len(calls) != 1:
                raise InvalidOutput
            call = calls[0]["function"]
            args = call["arguments"]
            ref = OrderRef.model_validate(json.loads(args) if isinstance(args, str) else args)
            return call["name"], ref.order_id, tokens
        except (ValueError, KeyError, TypeError, IndexError) as e:
            raise InvalidOutput from e
