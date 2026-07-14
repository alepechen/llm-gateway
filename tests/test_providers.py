"""
Stage-1 tests: the translators are pure, so these run with no network and no
API key. The load-bearing test is test_providers_are_indistinguishable -- that
is the actual claim of the provider abstraction.
"""

import httpx
import pytest
import respx

from app.providers import gemini, groq
from app.providers.spec import ProviderSpec
from app.transport.transport import execute, execute_stream
from app.schema import ChatRequest, Message, ProviderError

GROQ_MODEL = "llama-3.3-70b-versatile"
GEMINI_MODEL = "gemini-2.0-flash"

REQ = ChatRequest(
    messages=[
        Message(role="system", content="Be terse."),
        Message(role="user", content="Capital of France?"),
        Message(role="assistant", content="Paris."),
        Message(role="user", content="And of Spain?"),
    ],
    max_tokens=64,
    temperature=0.2,
)

# --- recorded provider responses (shapes as actually returned on the wire) ---

GROQ_RESPONSE = {
    "id": "chatcmpl-abc",
    "model": GROQ_MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Madrid."},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 21, "completion_tokens": 5, "total_tokens": 26},
}

GEMINI_RESPONSE = {
    "candidates": [
        {
            "content": {"parts": [{"text": "Madrid."}], "role": "model"},
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 21,
        "candidatesTokenCount": 5,
        "totalTokenCount": 26,
    },
    "modelVersion": GEMINI_MODEL,
}


def groq_spec() -> ProviderSpec:
    from functools import partial

    return ProviderSpec(
        name="groq",
        url=groq.URL,
        model=GROQ_MODEL,
        headers=lambda: {"Authorization": "Bearer test"},
        to_provider=partial(groq.to_provider, model=GROQ_MODEL),
        from_provider=groq.from_provider,
        from_stream_event=groq.from_stream_event,
    )


def gemini_spec() -> ProviderSpec:
    from functools import partial

    return ProviderSpec(
        name="gemini",
        url=gemini.url(GEMINI_MODEL),
        model=GEMINI_MODEL,
        headers=lambda: {"x-goog-api-key": "test"},
        to_provider=partial(gemini.to_provider, model=GEMINI_MODEL),
        from_provider=gemini.from_provider,
        from_stream_event=gemini.from_stream_event,
        stream_url=gemini.stream_url(GEMINI_MODEL),
    )


# --------------------------- request translation ---------------------------


def test_groq_to_provider():
    payload = groq.to_provider(REQ, model=GROQ_MODEL)
    assert payload["model"] == GROQ_MODEL
    assert payload["max_tokens"] == 64
    assert payload["temperature"] == 0.2
    # OpenAI wire keeps system inline and calls the assistant "assistant".
    assert [m["role"] for m in payload["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert "stream" not in payload


def test_groq_to_provider_stream_asks_for_usage():
    payload = groq.to_provider(REQ.model_copy(update={"stream": True}), model=GROQ_MODEL)
    assert payload["stream"] is True
    # Without include_usage a streamed call reports no tokens at all.
    assert payload["stream_options"] == {"include_usage": True}


def test_gemini_to_provider_hoists_system_and_renames_assistant():
    payload = gemini.to_provider(REQ, model=GEMINI_MODEL)
    assert payload["systemInstruction"] == {"parts": [{"text": "Be terse."}]}
    # System is gone from the conversation; "assistant" became "model".
    assert [c["role"] for c in payload["contents"]] == ["user", "model", "user"]
    assert payload["contents"][0]["parts"] == [{"text": "Capital of France?"}]
    assert payload["generationConfig"] == {"maxOutputTokens": 64, "temperature": 0.2}


def test_gemini_system_only_request_is_not_sent_empty():
    """Gemini 400s on an empty contents[], but a system-only request is legal here."""
    req = ChatRequest(messages=[Message(role="system", content="Say hi.")])
    payload = gemini.to_provider(req, model=GEMINI_MODEL)
    assert payload["contents"] == [{"role": "user", "parts": [{"text": "Say hi."}]}]
    assert "systemInstruction" not in payload


# --------------------------- response translation ---------------------------


def test_providers_are_indistinguishable():
    """
    The whole point of stage 1: two providers, two totally different wire
    formats, one identical answer. The caller cannot tell who served it.
    """
    from_groq = groq.from_provider(GROQ_RESPONSE, latency_ms=100)
    from_gemini = gemini.from_provider(GEMINI_RESPONSE, latency_ms=100)

    assert from_groq.content == from_gemini.content == "Madrid."
    assert from_groq.usage == from_gemini.usage
    assert from_groq.usage.input_tokens == 21
    assert from_groq.usage.output_tokens == 5
    assert from_groq.finish_reason == from_gemini.finish_reason == "stop"
    assert from_groq.latency_ms == from_gemini.latency_ms == 100


def test_finish_reason_is_normalized_not_just_lowercased():
    """MAX_TOKENS and "length" are the same event and must arrive with one name."""
    truncated_gemini = {
        **GEMINI_RESPONSE,
        "candidates": [
            {**GEMINI_RESPONSE["candidates"][0], "finishReason": "MAX_TOKENS"}
        ],
    }
    truncated_groq = {
        **GROQ_RESPONSE,
        "choices": [{**GROQ_RESPONSE["choices"][0], "finish_reason": "length"}],
    }
    assert gemini.from_provider(truncated_gemini, 1).finish_reason == "length"
    assert groq.from_provider(truncated_groq, 1).finish_reason == "length"


def test_gemini_safety_block_maps_to_content_filter():
    blocked = {**GEMINI_RESPONSE, "candidates": [{"finishReason": "SAFETY"}]}
    response = gemini.from_provider(blocked, 1)
    assert response.finish_reason == "content_filter"
    assert response.content == ""


def test_gemini_blocked_prompt_has_no_candidates():
    blocked = {"promptFeedback": {"blockReason": "SAFETY"}}
    assert gemini.from_provider(blocked, 1).finish_reason == "content_filter"


# --------------------------- stream translation ---------------------------


def test_groq_usage_only_final_frame_does_not_crash():
    """Groq's last frame has usage and an EMPTY choices list -- choices[0] would blow up."""
    frame = {"choices": [], "usage": {"prompt_tokens": 21, "completion_tokens": 5}}
    chunks = groq.from_stream_event(frame)
    assert len(chunks) == 1
    assert chunks[0].usage.input_tokens == 21
    assert chunks[0].usage.output_tokens == 5
    assert chunks[0].delta == ""


def test_groq_stream_text_frame():
    frame = {"choices": [{"delta": {"content": "Mad"}, "finish_reason": None}]}
    assert groq.from_stream_event(frame)[0].delta == "Mad"


def test_gemini_stream_frame_carries_text_and_usage():
    frame = {
        "candidates": [{"content": {"parts": [{"text": "Mad"}]}}],
        "usageMetadata": {"promptTokenCount": 21, "candidatesTokenCount": 2},
    }
    chunks = gemini.from_stream_event(frame)
    assert chunks[0].delta == "Mad"
    assert chunks[1].usage.output_tokens == 2


# --------------------------- transport ---------------------------


@pytest.mark.asyncio
@respx.mock
async def test_execute_measures_latency_and_normalizes():
    respx.post(groq.URL).mock(return_value=httpx.Response(200, json=GROQ_RESPONSE))
    async with httpx.AsyncClient() as client:
        response = await execute(client, groq_spec(), REQ)
    assert response.content == "Madrid."
    assert response.latency_ms >= 0


@pytest.mark.asyncio
@respx.mock
async def test_execute_stream_groq_accumulates_usage_from_final_frame():
    body = (
        'data: {"choices":[{"delta":{"content":"Mad"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"rid."}}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":21,"completion_tokens":5}}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(groq.URL).mock(return_value=httpx.Response(200, content=body.encode()))

    async with httpx.AsyncClient() as client:
        chunks = [c async for c in execute_stream(client, groq_spec(), REQ)]

    text = "".join(c.delta for c in chunks if not c.done)
    final = chunks[-1]
    assert text == "Madrid."
    assert final.done is True
    assert final.finish_reason == "stop"
    assert final.usage.input_tokens == 21
    assert final.usage.output_tokens == 5


@pytest.mark.asyncio
@respx.mock
async def test_execute_stream_gemini_keeps_latest_cumulative_usage():
    """Gemini restates usage every frame; the terminal chunk must carry the last."""
    body = (
        'data: {"candidates":[{"content":{"parts":[{"text":"Mad"}]}}],'
        '"usageMetadata":{"promptTokenCount":21,"candidatesTokenCount":2}}\n\n'
        'data: {"candidates":[{"content":{"parts":[{"text":"rid."}]},'
        '"finishReason":"STOP"}],'
        '"usageMetadata":{"promptTokenCount":21,"candidatesTokenCount":5}}\n\n'
    )
    spec = gemini_spec()
    respx.post(spec.sse_url).mock(
        return_value=httpx.Response(200, content=body.encode())
    )

    async with httpx.AsyncClient() as client:
        chunks = [c async for c in execute_stream(client, spec, REQ)]

    final = chunks[-1]
    assert "".join(c.delta for c in chunks if not c.done) == "Madrid."
    assert final.usage.output_tokens == 5
    assert final.finish_reason == "stop"


@pytest.mark.asyncio
@respx.mock
async def test_rate_limit_is_retryable_so_fallback_can_fire():
    respx.post(groq.URL).mock(
        return_value=httpx.Response(429, json={"error": {"message": "rate limited"}})
    )
    async with httpx.AsyncClient() as client:
        with pytest.raises(ProviderError) as exc:
            await execute(client, groq_spec(), REQ)

    assert exc.value.status == 429
    assert exc.value.retryable is True
    assert exc.value.provider == "groq"
    assert "rate limited" in exc.value.detail


@pytest.mark.asyncio
@respx.mock
async def test_bad_request_is_not_retryable():
    """A 400 would fail identically everywhere -- falling back would just burn quota."""
    respx.post(groq.URL).mock(
        return_value=httpx.Response(400, json={"error": {"message": "bad model"}})
    )
    async with httpx.AsyncClient() as client:
        with pytest.raises(ProviderError) as exc:
            await execute(client, groq_spec(), REQ)
    assert exc.value.retryable is False


@pytest.mark.asyncio
@respx.mock
async def test_timeout_becomes_retryable_599():
    respx.post(groq.URL).mock(side_effect=httpx.ConnectTimeout("timed out"))
    async with httpx.AsyncClient() as client:
        with pytest.raises(ProviderError) as exc:
            await execute(client, groq_spec(), REQ)
    assert exc.value.status == 599
    assert exc.value.retryable is True


# --------------------------- registry ---------------------------


def test_registry_skips_providers_without_a_key(monkeypatch):
    from app import config, providers

    monkeypatch.setattr(config, "GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    registry = providers.build_registry()
    assert list(registry) == ["groq"]

    monkeypatch.setattr(config, "GEMINI_API_KEY", "gem_test")
    registry = providers.build_registry()
    assert sorted(registry) == ["gemini", "groq"]
    # Distinct entries -- the stub collapsed both onto the name "gemini".
    assert registry["gemini"].model != registry["groq"].model
    assert registry["gemini"].sse_url.endswith("streamGenerateContent?alt=sse")
    assert registry["groq"].sse_url == groq.URL
