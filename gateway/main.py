import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from redis.exceptions import RedisError

from gateway.config import current_profile, load_config, tenant_keys
from gateway.contract import RequestError, parse_chat_request, request_id

DEFAULT_REDIS_URL = "redis://localhost:6379/0"
# Short, so an unreachable Redis fails a request quickly instead of hanging it.
REDIS_TIMEOUT_SECONDS = 0.5

# Logs carry IDs, sizes and error types, never prompts or keys.
log = logging.getLogger("gateway")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler())


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # A bad config or a missing tenant key stops startup here.
    app.state.config = load_config(current_profile())
    app.state.tenant_keys = tenant_keys(app.state.config)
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


def stub_completion(request_class: str) -> dict[str, Any]:
    """A fixed answer, until milestone 4 calls a provider."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request_class,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "This is a stub answer."},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    call_id = uuid.uuid4().hex
    try:
        call_id = request_id(request)
        chat = await parse_chat_request(
            request, request.app.state.config, request.app.state.tenant_keys
        )
    except RequestError as error:
        log.info("request_id=%s rejected=%s", call_id, error.code)
        response = error.response()
    else:
        log.info(
            "request_id=%s tenant=%s feature=%s class=%s input_bytes=%d",
            call_id,
            chat.tenant,
            chat.feature,
            chat.request_class,
            chat.input_bytes,
        )
        response = JSONResponse(stub_completion(chat.request_class))
    response.headers["x-request-id"] = call_id
    return response
