"""A fake model provider that speaks the OpenAI format and fails on demand.

POST /chaos         change some settings, keeping the rest
POST /chaos/reset   restore the defaults and zero the call count
GET  /chaos         current settings and the number of calls received
"""

import asyncio
import os
import random
import time
import uuid
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

HANG_POLL_SECONDS = 0.1


class Chaos(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error_rate: float = Field(0.0, ge=0.0, le=1.0)  # share of calls that fail
    status: Literal[401, 429, 500] = 500  # how those calls fail
    retry_after: int | None = Field(None, ge=0)  # seconds, sent with a 429
    content_filter: bool = False
    hang: bool = False  # never answer while this is on
    latency_ms: int = Field(0, ge=0)
    latency_every: int = Field(1, ge=1)  # delay every Nth call; 1 is every call


ERRORS = {
    401: ("authentication_error", "invalid_api_key"),
    429: ("rate_limit_error", "rate_limit_exceeded"),
    500: ("server_error", "internal_error"),
}


def error_response(chaos: Chaos) -> JSONResponse:
    error_type, code = ERRORS[chaos.status]
    headers = {}
    if chaos.status == 429 and chaos.retry_after is not None:
        headers["retry-after"] = str(chaos.retry_after)
    body = {"error": {"message": f"Injected {code}", "type": error_type, "code": code}}
    return JSONResponse(body, status_code=chaos.status, headers=headers)


def completion(name: str, request: dict[str, Any], filtered: bool) -> dict[str, Any]:
    content = None if filtered else f"This is a made-up answer from {name}."
    # Roughly four characters per token, which is enough for cost tests.
    prompt_tokens = max(1, len(str(request.get("messages", ""))) // 4)
    completion_tokens = len(content) // 4 if content else 0
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.get("model", name),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "content_filter" if filtered else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def create_app(name: str) -> FastAPI:
    """Each app has its own settings and count, so fakes never affect each other."""
    app = FastAPI(title=name)
    app.state.chaos = Chaos()
    app.state.calls = 0

    def snapshot() -> dict[str, Any]:
        return {**app.state.chaos.model_dump(), "calls": app.state.calls}

    @app.get("/chaos")
    async def read_chaos() -> dict[str, Any]:
        return snapshot()

    @app.post("/chaos")
    async def change_chaos(changes: dict[str, Any]) -> dict[str, Any]:
        try:
            app.state.chaos = Chaos.model_validate(
                {**app.state.chaos.model_dump(), **changes}
            )
        except ValidationError as error:
            detail = error.errors(include_url=False, include_context=False)
            raise HTTPException(422, detail) from error
        return snapshot()

    @app.post("/chaos/reset")
    async def reset_chaos() -> dict[str, Any]:
        app.state.chaos = Chaos()
        app.state.calls = 0
        return snapshot()

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        body: dict[str, Any], request: Request
    ) -> dict[str, Any] | JSONResponse:
        app.state.calls += 1
        call_number = app.state.calls
        chaos: Chaos = app.state.chaos

        if chaos.latency_ms and call_number % chaos.latency_every == 0:
            await asyncio.sleep(chaos.latency_ms / 1000)
        # Read the live settings, so switching hang off releases waiting calls.
        while app.state.chaos.hang and not await request.is_disconnected():  # noqa: ASYNC110
            await asyncio.sleep(HANG_POLL_SECONDS)
        if random.random() < chaos.error_rate:
            return error_response(chaos)
        return completion(name, body, filtered=chaos.content_filter)

    return app


app = create_app(os.environ.get("FAKE_NAME", "fake"))
