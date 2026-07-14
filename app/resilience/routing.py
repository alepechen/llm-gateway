"""
Provider selection. Framework-free on purpose: this layer decides *which*
provider serves a request, so the fallback chain in stage 4 can reuse it
without dragging FastAPI along.
"""

from collections.abc import Iterator

from app.policy.teams import TeamConfig
from app.providers.spec import ProviderSpec
from app.schema import PolicyError


def route(
    team: TeamConfig,
    requested: str | None,
    providers: dict[str, ProviderSpec],
    rr: Iterator[str],
) -> ProviderSpec:
    if requested:
        if requested not in providers:
            raise PolicyError(400, f"Unknown provider '{requested}'")
        if not team.can_use(requested):
            raise PolicyError(
                403,
                f"Team '{team.name}' ({team.plan} plan) may not use '{requested}'",
            )
        return providers[requested]

    # No explicit provider: round-robin, skipping ones this team can't use.
    for _ in range(len(providers)):
        name = next(rr)
        if team.can_use(name):
            return providers[name]

    raise PolicyError(403, f"Team '{team.name}' has no allowed providers")
