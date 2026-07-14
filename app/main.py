from __future__ import annotations

import itertools
import logging
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from app.policy.auth import authenticate
from app.policy.teams import TeamConfig, YamlTeamStore
from app.providers import build_registry
from app.schema import ChatRequest, PolicyError, ProviderError
from app.service import chat

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("gateway")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient()
    app.state.providers = build_registry(app.state.http)
    app.state.teams = YamlTeamStore("teams.yaml")
    # One round-robin cycle per team would be fairer; a shared one is fine
    # for now since routing re-checks each team's allowlist anyway.
    app.state.rr = itertools.cycle(app.state.providers.keys())
    yield
    await app.state.http.aclose()


app = FastAPI(title="LLM Gateway", lifespan=lifespan)


@app.exception_handler(ProviderError)
async def _upstream_failed(request: Request, exc: ProviderError) -> JSONResponse:
    log.error("chat_error provider=%s status=%d: %s", exc.provider, exc.status, exc.detail)
    return JSONResponse(
        status_code=502,
        content={"error": f"upstream error from {exc.provider}: {exc.detail}"},
    )


@app.exception_handler(PolicyError)
async def _policy_refused(request: Request, exc: PolicyError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"error": exc.detail})


@app.post("/v1/chat/completions")
async def chat_endpoint(
    request: Request,
    req: ChatRequest,
    team: Annotated[TeamConfig, Depends(authenticate)],
):
    state = request.app.state
    return await chat(state.http, state.providers, state.rr, req, team)


@app.get("/v1/me")
async def whoami(team: Annotated[TeamConfig, Depends(authenticate)]):
    """Lets a team inspect its own plan/limits."""
    return team.model_dump()
