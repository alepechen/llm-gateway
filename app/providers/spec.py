from collections.abc import Callable
from dataclasses import dataclass

from app.schema import ChatRequest, ChatResponse, StreamChunk


@dataclass(frozen=True)
class ProviderSpec:
    """
    A provider is data, not a subclass: a URL, some headers, and three pure
    translation functions. All I/O happens in transport.execute, which is the
    only place in the provider layer that touches the network.

    The translators are pure and synchronous, so they are testable against
    recorded provider payloads with no network and no API key.

    to_provider and the URLs must already have the model bound into them --
    to_provider takes only the request, and Gemini encodes the model in the
    path -- so build_registry binds both when it constructs the spec.
    """

    name: str
    url: str
    model: str
    headers: Callable[[], dict]                          # () -> auth headers
    to_provider: Callable[[ChatRequest], dict]           # unified -> provider request
    from_provider: Callable[[dict, int], ChatResponse]   # (provider response, latency) -> unified
    from_stream_event: Callable[[dict], list[StreamChunk]]  # one SSE frame -> 0+ unified chunks
    stream_url: str | None = None                        # Gemini's differs; others reuse url

    @property
    def sse_url(self) -> str:
        return self.stream_url or self.url
