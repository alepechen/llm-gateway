"""
The tee: pass chunks through untouched while accumulating them, so the client
gets tokens in real time and the log still gets the settled response.

Knows nothing about SSE framing (sse.py) or provider dialects (providers/).
Takes a chunk iterator, yields payload dicts -- so it is testable against a
fake chunk iterator with no network.
"""

import logging
import time
from typing import Any, AsyncIterator

from app.policy.teams import TeamConfig
from app.providers.spec import ProviderSpec
from app.schema import ProviderError, StreamChunk, Usage

log = logging.getLogger("gateway")


async def observe(
    source: AsyncIterator[StreamChunk],
    provider: ProviderSpec,
    team: TeamConfig,
    start: float | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """
    `start` is passed in when the caller has already pulled the first chunk to
    check for an upstream error; measuring from here would drop time-to-first-token
    out of the reported latency.
    """
    start = time.monotonic() if start is None else start
    parts: list[str] = []

    try:
        async for chunk in source:
            if chunk.done:
                latency_ms = int((time.monotonic() - start) * 1000)
                usage = chunk.usage or Usage()

                log.info(
                    "stream_complete team=%s provider=%s latency_ms=%d "
                    "in_tokens=%d out_tokens=%d finish=%s chars=%d",
                    team.name, provider.name, latency_ms,
                    usage.input_tokens, usage.output_tokens,
                    chunk.finish_reason, sum(map(len, parts)),
                )
                log.debug("full_response team=%s: %s", team.name, "".join(parts))

                yield {
                    "done": True,
                    "usage": usage.model_dump(),
                    "finish_reason": chunk.finish_reason,
                    "latency_ms": latency_ms,
                    "model": f"gateway/{provider.name}",
                }
            else:
                parts.append(chunk.delta)
                yield {"delta": chunk.delta}

    except ProviderError as e:
        # The status line went out with the first chunk, so a mid-stream failure
        # can only be reported in-band. Pre-first-byte failures never reach here:
        # service.chat primes the source and lets them surface as a real 502.
        log.error(
            "stream_error team=%s provider=%s status=%d: %s",
            team.name, e.provider, e.status, e.detail,
        )
        yield {"error": f"upstream error from {e.provider}"}
