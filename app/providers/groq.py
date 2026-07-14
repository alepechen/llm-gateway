"""
Groq translation layer. Pure functions only -- no I/O, no state.

Groq speaks the OpenAI chat-completions wire format, so these translators also
serve as the OpenAI ones: adding real OpenAI later is a new spec entry pointing
at these same functions with a different url/model/headers.
"""

from app.config import GROQ_API_KEY
from app.schema import ChatRequest, ChatResponse, StreamChunk, Usage

URL = "https://api.groq.com/openai/v1/chat/completions"

# Groq's finish reasons -> the gateway's vocabulary. A caller must not be able
# to tell who served the request, so provider-specific values stop here.
_FINISH = {
    "stop": "stop",
    "length": "length",
    "content_filter": "content_filter",
    "tool_calls": "stop",
    "function_call": "stop",
}


def headers() -> dict:
    return {"Authorization": f"Bearer {GROQ_API_KEY}"}


def to_provider(req: ChatRequest, *, model: str) -> dict:
    """Unified -> Groq. The OpenAI shape is already the unified shape, near enough."""
    payload = {
        "model": model,
        "messages": [{"role": m.role, "content": m.content} for m in req.messages],
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
    }
    if req.stream:
        payload["stream"] = True
        # Without this, a streamed response reports no usage at all -- which
        # would leave the budget stage blind to every streaming request.
        payload["stream_options"] = {"include_usage": True}
    return payload


def from_provider(raw: dict, latency_ms: int) -> ChatResponse:
    """Groq -> unified."""
    choices = raw.get("choices") or []
    if not choices:
        raise ValueError("groq returned no choices")

    choice = choices[0]
    usage = raw.get("usage") or {}
    return ChatResponse(
        content=choice.get("message", {}).get("content") or "",
        model=raw.get("model", ""),
        usage=Usage(
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        ),
        latency_ms=latency_ms,
        finish_reason=_FINISH.get(choice.get("finish_reason"), "stop"),
    )


def from_stream_event(event: dict) -> list[StreamChunk]:
    """
    One Groq SSE frame -> 0+ unified chunks.

    The last frame carries usage and an EMPTY choices list, so choices[0] is not
    safe here. Usage and finish_reason ride along on whatever chunk observed
    them; transport.execute_stream is what accumulates them and emits the
    terminal done chunk.
    """
    chunks: list[StreamChunk] = []

    for choice in event.get("choices") or []:
        text = (choice.get("delta") or {}).get("content") or ""
        finish = choice.get("finish_reason")
        if text or finish:
            chunks.append(
                StreamChunk(
                    delta=text,
                    finish_reason=_FINISH.get(finish, "stop") if finish else None,
                )
            )

    if usage := event.get("usage"):
        chunks.append(
            StreamChunk(
                usage=Usage(
                    input_tokens=usage.get("prompt_tokens", 0),
                    output_tokens=usage.get("completion_tokens", 0),
                )
            )
        )

    return chunks
