"""
The only code in the provider layer that touches the network.

Everything provider-specific is a pure function hanging off a ProviderSpec;
everything here is generic. That split is what makes fallback possible later:
retrying against a different provider is just calling execute() with a
different spec.
"""

import json
import time
from collections.abc import AsyncIterator

import httpx

from app.config import REQUEST_TIMEOUT_S
from app.providers.spec import ProviderSpec
from app.schema import ChatRequest, ChatResponse, ProviderError, StreamChunk

# Synthetic status for a transport failure that never produced an HTTP response
# (timeout, connection refused/reset). Retryable, per schema.ProviderError.
TRANSPORT_FAILURE = 599


def _detail(response: httpx.Response, body: str) -> str:
    """Pull a human-readable message out of whatever error shape came back."""
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return body[:500]

    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)[:500]
        if error:
            return str(error)[:500]
    return body[:500]


async def execute(
    client: httpx.AsyncClient, spec: ProviderSpec, req: ChatRequest
) -> ChatResponse:
    payload = spec.to_provider(req)                                  # pure
    start = time.monotonic()
    raw = await _post(client, spec, spec.url, payload)               # the ONLY http code
    latency_ms = int((time.monotonic() - start) * 1000)
    return spec.from_provider(raw, latency_ms)                       # pure


async def execute_stream(
    client: httpx.AsyncClient, spec: ProviderSpec, req: ChatRequest
) -> AsyncIterator[StreamChunk]:
    """
    Streaming mirror of execute. The translator turns one SSE frame into 0+
    chunks; accumulating across frames is this function's job, because the two
    providers disagree about when usage shows up -- Groq sends it once on a
    final frame with no choices, Gemini restates it on every frame. A translator
    that had to track that across calls could not be pure.
    """
    payload = spec.to_provider(req.model_copy(update={"stream": True}))

    usage = None
    finish_reason = None

    async for event in _post_sse(client, spec, spec.sse_url, payload):
        for chunk in spec.from_stream_event(event):
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason
            if chunk.delta:
                yield StreamChunk(delta=chunk.delta)

    yield StreamChunk(
        done=True,
        usage=usage or None,
        finish_reason=finish_reason or "stop",
    )


async def _post(
    client: httpx.AsyncClient, spec: ProviderSpec, url: str, payload: dict
) -> dict:
    try:
        response = await client.post(
            url, headers=spec.headers(), json=payload, timeout=REQUEST_TIMEOUT_S
        )
    except httpx.TimeoutException as exc:
        raise ProviderError(spec.name, TRANSPORT_FAILURE, f"timeout: {exc}") from exc
    except httpx.TransportError as exc:
        raise ProviderError(spec.name, TRANSPORT_FAILURE, str(exc)) from exc

    if response.is_error:
        raise ProviderError(
            spec.name, response.status_code, _detail(response, response.text)
        )

    try:
        return response.json()
    except ValueError as exc:
        # A 200 whose body is not JSON means the provider is broken, not us.
        raise ProviderError(spec.name, 502, f"malformed response: {exc}") from exc


async def _post_sse(
    client: httpx.AsyncClient, spec: ProviderSpec, url: str, payload: dict
) -> AsyncIterator[dict]:
    try:
        async with client.stream(
            "POST", url, headers=spec.headers(), json=payload, timeout=REQUEST_TIMEOUT_S
        ) as response:
            if response.is_error:
                # The body has not been read yet on a streaming response, so the
                # error message has to be pulled down explicitly.
                body = (await response.aread()).decode(errors="replace")
                raise ProviderError(
                    spec.name, response.status_code, _detail(response, body)
                )

            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue                      # comments, blank keep-alives
                data = line[len("data:"):].strip()
                if not data:
                    continue
                if data == "[DONE]":              # OpenAI-style sentinel
                    break
                try:
                    yield json.loads(data)
                except ValueError:
                    continue                      # skip an unparseable frame
    except httpx.TimeoutException as exc:
        raise ProviderError(spec.name, TRANSPORT_FAILURE, f"timeout: {exc}") from exc
    except httpx.TransportError as exc:
        raise ProviderError(spec.name, TRANSPORT_FAILURE, str(exc)) from exc
