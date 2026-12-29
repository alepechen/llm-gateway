import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from redis.asyncio import Redis
from redis.exceptions import RedisError

DEFAULT_REDIS_URL = "redis://localhost:6379/0"
# Short, so an unreachable Redis fails a request quickly instead of hanging it.
REDIS_TIMEOUT_SECONDS = 0.5


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # The client connects lazily, so the process starts even when Redis is down.
    app.state.redis = Redis.from_url(
        os.environ.get("REDIS_URL", DEFAULT_REDIS_URL),
        socket_connect_timeout=REDIS_TIMEOUT_SECONDS,
        socket_timeout=REDIS_TIMEOUT_SECONDS,
    )
    try:
        yield
    finally:
        await app.state.redis.aclose()


app = FastAPI(title="llm-gateway", lifespan=lifespan)


@app.get("/healthz")
async def healthz(request: Request) -> dict[str, str]:
    """The process is up, and whether Redis is reachable.

    Always 200: losing Redis must not mark the process unhealthy.
    """
    try:
        await request.app.state.redis.ping()
    except RedisError:
        return {"status": "ok", "redis": "unreachable"}
    return {"status": "ok", "redis": "ok"}
