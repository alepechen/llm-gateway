"""
The provider registry.

A provider is registered only if its API key is present, so a gateway running
with one key configured is a working gateway with one provider -- which is what
the fallback stage needs in order to skip a provider it cannot use.
"""

from functools import partial

import httpx

from app import config
from app.providers import gemini, groq
from app.providers.spec import ProviderSpec
from app.transport.transport import execute, execute_stream

__all__ = ["ProviderSpec", "build_registry", "execute", "execute_stream"]


def build_registry(client: httpx.AsyncClient | None = None) -> dict[str, ProviderSpec]:
    """
    Bind each provider's model into its translators and URLs.

    to_provider takes only the request, and Gemini puts the model in the path,
    so the model has to be bound here rather than passed at call time.

    `client` is accepted for symmetry with callers that hold one connection pool
    for the process; the specs themselves are stateless and do not need it.
    """
    specs: list[ProviderSpec] = []

    if config.GROQ_API_KEY:
        specs.append(
            ProviderSpec(
                name="groq",
                url=groq.URL,
                model=config.GROQ_MODEL,
                headers=groq.headers,
                to_provider=partial(groq.to_provider, model=config.GROQ_MODEL),
                from_provider=groq.from_provider,
                from_stream_event=groq.from_stream_event,
            )
        )

    if config.GEMINI_API_KEY:
        specs.append(
            ProviderSpec(
                name="gemini",
                url=gemini.url(config.GEMINI_MODEL),
                model=config.GEMINI_MODEL,
                headers=gemini.headers,
                to_provider=partial(gemini.to_provider, model=config.GEMINI_MODEL),
                from_provider=gemini.from_provider,
                from_stream_event=gemini.from_stream_event,
                stream_url=gemini.stream_url(config.GEMINI_MODEL),
            )
        )

    return {spec.name: spec for spec in specs}
