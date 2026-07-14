"""
Composition. Given a team and a request: pick a provider, execute, shape the
response. The layers stay independent -- conceptually the streaming path is

    sse_encode(observe(execute_stream(spec, req)))

-- and this is the only place that knows the order they stack in.

Errors are not caught here. ProviderError and PolicyError are handled by the
app-level exception handlers in main.py, which is what lets a failure during
stream priming still come back as a real HTTP status.
"""

import logging
import time
from collections.abc import AsyncIterator, Iterator

import httpx
from fastapi import Response
from fastapi.responses import StreamingResponse

from app.policy.teams import TeamConfig
from app.providers.spec import ProviderSpec
from app.resilience.routing import route
from app.schema import ChatRequest, StreamChunk
from app.streaming.observe import observe
from app.streaming.sse import sse_encode
from app.transport.transport import execute, execute_stream

log = logging.getLogger("gateway")


async def chat(
    client: httpx.AsyncClient,
    providers: dict[str, ProviderSpec],
    rr: Iterator[str],
    req: ChatRequest,
    team: TeamConfig,
) -> Response:
    spec = route(team, req.provider, providers, rr)

    if req.stream:
        return await _stream(client, spec, req, team)

    resp = await execute(client, spec, req)
    log.info(
        "chat_complete team=%s provider=%s latency_ms=%d in_tokens=%d out_tokens=%d",
        team.name, spec.name, resp.latency_ms,
        resp.usage.input_tokens, resp.usage.output_tokens,
    )
    return resp


async def _stream(
    client: httpx.AsyncClient,
    spec: ProviderSpec,
    req: ChatRequest,
    team: TeamConfig,
) -> StreamingResponse:
    """
    An async generator runs nothing until its first __anext__, so handing one
    straight to StreamingResponse would commit a 200 and the headers before the
    provider had even been called -- an upstream 429 would reach the client as a
    200 with an error in the body, and stage-4 fallback would have nowhere to go.

    Pulling the first chunk here, above observe (which converts ProviderError
    into an in-band error event), keeps that failure an exception: it propagates
    out of chat() to the handler in main.py and becomes a 502.
    """
    start = time.monotonic()
    source = execute_stream(client, spec, req)
    first = await anext(source)          # upstream errors surface here, pre-200

    pipeline = sse_encode(observe(_prepend(first, source), spec, team, start=start))
    return StreamingResponse(
        pipeline,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _prepend(
    first: StreamChunk, rest: AsyncIterator[StreamChunk]
) -> AsyncIterator[StreamChunk]:
    yield first
    async for chunk in rest:
        yield chunk
