from typing import Literal
from pydantic import BaseModel, Field

class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    max_tokens: int = 1024
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    # Model tier: the fallback chain is defined per tier, not per model.
    tier: Literal["fast", "premium"] = "fast"
    # Optional routing hint; if omitted, the gateway picks a provider.
    provider: str | None = None
    stream: bool = False
    # Priority class: realtime (user-facing, default) or batch (background).
    priority: Literal["realtime", "batch"] = "realtime"


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class ChatResponse(BaseModel):
    content: str
    model: str            # normalized: gateway model alias, not raw provider name
    usage: Usage
    latency_ms: int
    finish_reason: str = "stop"


class StreamChunk(BaseModel):
    """Normalized streaming event. Exactly one of delta / done is meaningful."""
    delta: str = ""
    done: bool = False
    usage: Usage | None = None          # populated on the final chunk when known
    finish_reason: str | None = None    # populated on the final chunk


class PolicyError(Exception):
    """
    The team is not allowed to do this: a disallowed provider, no usable
    provider, later a blown budget or rate limit. Distinct from ProviderError
    because nothing upstream failed -- the request was refused here, and
    retrying it against a different provider would be a policy bypass.
    """

    def __init__(self, status: int, detail: str):
        self.status = status
        self.detail = detail
        super().__init__(detail)


class ProviderError(Exception):
    """
    status 599 is synthetic: transport-level failure (timeout, connection
    refused/reset) that never produced an HTTP response.

    retryable  => safe to re-issue the request (elsewhere): the provider
                  failed, not the request. Non-retryable errors (auth,
                  malformed request, content policy) would fail identically
                  anywhere — and falling back on a content refusal would be
                  policy bypass — so they surface to the caller directly.
    """

    RETRYABLE_STATUSES = frozenset({408, 429, 599})

    def __init__(self, provider: str, status: int, detail: str):
        self.provider = provider
        self.status = status
        self.detail = detail
        super().__init__(f"[{provider}] {status}: {detail}")

    @property
    def retryable(self) -> bool:
        return self.status in self.RETRYABLE_STATUSES or self.status >= 500