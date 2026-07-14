"""
Gemini translation layer. Pure functions only -- no I/O, no state.

Gemini is the awkward one, and that is the point: if the abstraction survives
Gemini it will survive anything. It separates the system instruction from the
conversation, calls the assistant "model", wraps content in parts[], and puts
the model name in the URL rather than the body.
"""

from app.config import GEMINI_API_KEY
from app.schema import ChatRequest, ChatResponse, StreamChunk, Usage

BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Gemini's finish reasons -> the gateway's vocabulary. SAFETY and RECITATION
# both mean "the provider refused", which is not the same event as "the model
# stopped naturally", and the fallback logic later depends on the difference.
_FINISH = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "BLOCKLIST": "content_filter",
}


def url(model: str) -> str:
    return f"{BASE}/{model}:generateContent"


def stream_url(model: str) -> str:
    return f"{BASE}/{model}:streamGenerateContent?alt=sse"


def headers() -> dict:
    return {"x-goog-api-key": GEMINI_API_KEY}


def to_provider(req: ChatRequest, *, model: str) -> dict:
    """
    Unified -> Gemini. `model` is unused in the body (it lives in the URL), but
    the signature stays uniform so the registry can bind every provider alike.
    """
    system_parts = [m.content for m in req.messages if m.role == "system"]
    contents = [
        {
            "role": "model" if m.role == "assistant" else "user",
            "parts": [{"text": m.content}],
        }
        for m in req.messages
        if m.role != "system"
    ]

    # Gemini rejects an empty contents[] with a 400. A system-only request is
    # legal in the unified schema, so demote the system prompt to a user turn
    # rather than emitting a request we know the provider will refuse.
    if not contents and system_parts:
        contents = [{"role": "user", "parts": [{"text": "\n".join(system_parts)}]}]
        system_parts = []

    payload: dict = {
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": req.max_tokens,
            "temperature": req.temperature,
        },
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
    return payload


def _usage(raw: dict) -> Usage:
    meta = raw.get("usageMetadata") or {}
    return Usage(
        input_tokens=meta.get("promptTokenCount", 0),
        output_tokens=meta.get("candidatesTokenCount", 0),
    )


def _text(candidate: dict) -> str:
    parts = (candidate.get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts)


def from_provider(raw: dict, latency_ms: int) -> ChatResponse:
    """Gemini -> unified."""
    candidates = raw.get("candidates") or []
    if not candidates:
        # Happens when the prompt itself is blocked: no candidates, just a
        # promptFeedback explaining why.
        blocked = (raw.get("promptFeedback") or {}).get("blockReason")
        if blocked:
            return ChatResponse(
                content="",
                model=raw.get("modelVersion", ""),
                usage=_usage(raw),
                latency_ms=latency_ms,
                finish_reason="content_filter",
            )
        raise ValueError("gemini returned no candidates")

    candidate = candidates[0]
    return ChatResponse(
        content=_text(candidate),
        model=raw.get("modelVersion", ""),
        usage=_usage(raw),
        latency_ms=latency_ms,
        finish_reason=_FINISH.get(candidate.get("finishReason"), "stop"),
    )


def from_stream_event(event: dict) -> list[StreamChunk]:
    """
    One Gemini SSE frame -> 0+ unified chunks.

    Gemini restates usageMetadata on EVERY frame, cumulatively, so the last one
    seen wins. transport.execute_stream keeps the latest and puts it on the
    terminal chunk -- which is why this function does not need to remember
    anything between calls, and can stay pure.
    """
    chunks: list[StreamChunk] = []

    for candidate in event.get("candidates") or []:
        text = _text(candidate)
        finish = candidate.get("finishReason")
        if text or finish:
            chunks.append(
                StreamChunk(
                    delta=text,
                    finish_reason=_FINISH.get(finish, "stop") if finish else None,
                )
            )

    if "usageMetadata" in event:
        chunks.append(StreamChunk(usage=_usage(event)))

    return chunks
