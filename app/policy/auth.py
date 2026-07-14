from typing import Annotated

from fastapi import Header, HTTPException, Request

from app.policy.teams import TeamConfig


async def authenticate(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> TeamConfig:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing bearer token")
    team = request.app.state.teams.get_team_by_key(authorization.removeprefix("Bearer ").strip())
    if team is None:
        raise HTTPException(401, "Invalid API key")
    return team
