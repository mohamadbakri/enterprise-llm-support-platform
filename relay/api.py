import asyncio
import os
import secrets
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import Depends, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .agent import Agent
from .contracts import Answer, Decision, OrderRef, Question
from .provider import Provider
from .search import Index
from .store import Store


def build(agent=None):
    keys = {r: os.getenv(r.upper() + "_TOKEN", "demo-" + r) for r in ("rider", "other", "reviewer")}
    if len(set(keys.values())) != 3 or not all(k and k.isascii() for k in keys.values()):
        raise ValueError("Set three distinct non-empty ASCII credentials")

    @asynccontextmanager
    async def lifespan(app):
        if agent is None:
            dsn = os.getenv("DATABASE_URL", "")
            app.state.agent = Agent(Index(dsn), Store(dsn, os.getenv("REDIS_URL")), Provider())
        else:
            app.state.agent = agent
        app.state.trace = None
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            from langfuse import get_client

            app.state.trace = get_client()
        try:
            yield
        finally:
            if app.state.trace:
                app.state.trace.flush()
            if agent is None:
                await app.state.agent.provider.close()
                if app.state.agent.store.redis is not None:
                    app.state.agent.store.redis.close()

    app = FastAPI(title="Relay | Cycle support", lifespan=lifespan)

    def identity(c: HTTPAuthorizationCredentials = Depends(HTTPBearer(auto_error=False))):
        for name, k in keys.items():
            if c and secrets.compare_digest(c.credentials.encode(), k.encode()):
                return name
        raise HTTPException(401, "Missing or invalid access token")

    def customer(name=Depends(identity)):
        if name == "reviewer":
            raise HTTPException(403, "Customer role required")
        return name

    def reviewer(name=Depends(identity)):
        if name != "reviewer":
            raise HTTPException(403, "Reviewer role required")

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(
            status_code=422,
            content={"detail": "Invalid request. Use a single order and omit private details."},
        )

    @app.get("/ready")
    def ready():
        return {
            "service": "relay",
            "backend": app.state.agent.provider.backend,
            "memory": app.state.agent.store.redis is not None,
        }

    @app.post("/ask", response_model=Answer)
    async def ask(q: Question, user=Depends(customer)):
        start = perf_counter()
        try:
            async with asyncio.timeout(110):
                ans = await app.state.agent.run(user, q)
        except Exception as exc:
            raise HTTPException(
                503, "Support service unavailable. Check model and storage connections."
            ) from exc
        if app.state.trace:
            # Only attach operational metadata. Never include messages, order IDs or credentials.
            try:
                with app.state.trace.start_as_current_observation(
                    name="relay.answer",
                    as_type="span",
                    metadata={
                        "provider": app.state.agent.provider.backend,
                        "version": ans.prompt_version,
                        "tokens": ans.tokens,
                        "cached": ans.cached,
                        "status": ans.status,
                        "latency_ms": int((perf_counter() - start) * 1000),
                    },
                ):
                    pass
            except Exception:
                import logging

                logging.warning("Observability unavailable")
        return ans

    @app.post("/reviews")
    def submit(ref: OrderRef, user=Depends(customer)):
        state = app.state.agent.store.submit(user, ref.order_id)
        if state is None:
            raise HTTPException(404, "No eligible order")
        return {"state": state}

    @app.get("/reviews", dependencies=[Depends(reviewer)])
    def pending():
        return {"pending": app.state.agent.store.pending()}

    @app.post("/reviews/{order_id}", dependencies=[Depends(reviewer)])
    def decide(order_id: str, d: Decision):
        if not app.state.agent.store.decide(order_id, d.decision):
            raise HTTPException(409, "No pending review for that order")
        return {"state": d.decision}

    return app


app = build()
