"""What a request must look like. Bad requests are refused before any model call."""

import hmac
import json
import re
import uuid
from dataclasses import dataclass
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from gateway.config import Config, RequestClass

# Room for the JSON around the messages; anything longer is refused unread.
BODY_OVERHEAD_BYTES = 16_384
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,128}")
ROLES = {"system", "developer", "user", "assistant"}


class RequestError(Exception):
    def __init__(
        self, code: str, message: str, param: str | None = None, status: int = 400
    ) -> None:
        super().__init__(message)
        self.code, self.message, self.param, self.status = code, message, param, status

    def response(self) -> JSONResponse:
        error = {
            "message": self.message,
            "type": "invalid_request_error",
            "param": self.param,
            "code": self.code,
        }
        # Without this header the OpenAI SDK may retry and add load.
        return JSONResponse({"error": error}, self.status, {"x-should-retry": "false"})


@dataclass(frozen=True)
class ChatRequest:
    tenant: str
    feature: str
    request_class: RequestClass
    messages: list[dict[str, Any]]
    max_tokens: int
    input_bytes: int


def request_id(request: Request) -> str:
    """The caller's X-Request-Id, or a new one."""
    given = request.headers.get("x-request-id")
    if given is None:
        return uuid.uuid4().hex
    if not REQUEST_ID_PATTERN.fullmatch(given):
        raise RequestError(
            "invalid_request_id",
            "X-Request-Id must be 1 to 128 letters, digits, dots, dashes or "
            "underscores",
            "X-Request-Id",
        )
    return given


def authenticate(request: Request, keys: dict[str, str]) -> str:
    """The tenant that owns the bearer key."""
    scheme, _, key = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer":
        for tenant, expected in keys.items():
            if hmac.compare_digest(key.encode(), expected.encode()):
                return tenant
    raise RequestError(
        "invalid_api_key", "Missing or unknown API key", "Authorization", 401
    )


async def read_body(request: Request, limit: int) -> dict[str, Any]:
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > limit:
            raise RequestError("request_too_large", f"Body is over {limit} bytes")
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise RequestError("invalid_json", "Body is not valid JSON") from error
    if not isinstance(body, dict):
        raise RequestError("invalid_json", "Body must be a JSON object")
    return body


def check_messages(messages: Any) -> None:
    def is_text(content: Any) -> bool:
        if isinstance(content, str):
            return True
        return isinstance(content, list) and all(
            isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
            for part in content
        )

    if not isinstance(messages, list) or not messages:
        raise RequestError(
            "invalid_messages", "messages must be a non-empty list", "messages"
        )
    for message in messages:
        if (
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or message["role"] not in ROLES
            or not is_text(message.get("content"))
        ):
            raise RequestError(
                "invalid_messages",
                f"Each message needs a role ({', '.join(sorted(ROLES))}) and text "
                "content",
                "messages",
            )


def output_cap(body: dict[str, Any], cap: int) -> int:
    """The output limit to use: the caller's, if given and within the cap."""
    result = cap
    for name in ("max_tokens", "max_completion_tokens"):
        value = body.get(name)
        if value is None:
            continue
        if type(value) is not int or not 1 <= value <= cap:
            raise RequestError(
                "invalid_max_tokens", f"{name} must be from 1 to {cap}", name
            )
        result = min(result, value)
    return result


async def parse_chat_request(
    request: Request, config: Config, keys: dict[str, str]
) -> ChatRequest:
    # The key is checked first, so an unknown caller's body is never read.
    tenant = authenticate(request, keys)

    feature = request.headers.get("x-feature")
    if feature not in config.features:
        raise RequestError(
            "invalid_feature",
            f"X-Feature must be one of: {', '.join(config.features)}",
            "X-Feature",
        )

    limits = config.request_limits
    body = await read_body(request, limits.max_input_bytes + BODY_OVERHEAD_BYTES)

    request_class = body.get("model")
    if not isinstance(request_class, str) or request_class not in config.classes:
        raise RequestError(
            "unknown_model",
            f"model must be one of: {', '.join(config.classes)}",
            "model",
        )
    if body.get("stream") not in (None, False):
        raise RequestError(
            "stream_not_supported", "Streaming is not supported", "stream"
        )
    if body.get("n") not in (None, 1):
        raise RequestError("n_not_supported", "Only n=1 is supported", "n")

    messages = body.get("messages")
    check_messages(messages)
    # JSON may carry half of a surrogate pair, which cannot be sent to a provider.
    try:
        input_bytes = len(json.dumps(messages, ensure_ascii=False).encode())
    except UnicodeEncodeError as error:
        raise RequestError(
            "invalid_messages", "messages hold invalid Unicode", "messages"
        ) from error
    if input_bytes > limits.max_input_bytes:
        raise RequestError(
            "request_too_large",
            f"messages are {input_bytes} bytes; the limit is {limits.max_input_bytes}",
            "messages",
        )

    return ChatRequest(
        tenant=tenant,
        feature=feature,
        request_class=request_class,
        messages=messages,
        max_tokens=output_cap(body, limits.max_output_tokens),
        input_bytes=input_bytes,
    )
