"""
Team authentication & configuration for the LLM gateway (stage 2).

Storage is behind the TeamStore protocol so YAML can later be swapped
for SQLite/Postgres without touching the gateway code.

Key handling: teams.yaml stores only SHA-256 hashes of API keys.
Generate a key + hash pair with:

    python teams.py new-key
"""

from __future__ import annotations

import hashlib
import secrets
import sys
from pathlib import Path
from typing import Protocol

import yaml
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Team configuration schema
# ---------------------------------------------------------------------------

class PriorityLimits(BaseModel):
    rpm: int = 60          # requests per minute
    tpm: int = 100_000     # LLM tokens per minute


def _default_rate_limits() -> dict[str, PriorityLimits]:
    return {
        "realtime": PriorityLimits(rpm=60, tpm=100_000),
        "batch": PriorityLimits(rpm=20, tpm=50_000),
    }


class TeamConfig(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    name: str
    plan: str = "standard"
    # Providers this team may use ("*" = all registered providers).
    allowed_providers: list[str] = Field(default_factory=lambda: ["*"])
    # Priority classes this team may request. Don't trust the caller's
    # self-declared priority: a batch pipeline claiming "realtime" is
    # exactly what this list prevents.
    allowed_priorities: list[str] = Field(
        default_factory=lambda: ["realtime", "batch"]
    )
    # Token-bucket limits per priority class (tiered limits).
    rate_limits: dict[str, PriorityLimits] = Field(
        default_factory=_default_rate_limits
    )
    # Budget cap in USD over a monthly or daily window; <= 0 disables budgeting.
    budget_usd: float = 100.0
    budget_period: str = "monthly"   # "monthly" | "daily"
    # Enrichment pipeline specs from teams.yaml (raw), and the built pipeline.
    enrichment: list[dict] = Field(default_factory=list)
    pipeline: object | None = Field(default=None, exclude=True)  # EnrichmentPipeline

    def can_use(self, provider_name: str) -> bool:
        return "*" in self.allowed_providers or provider_name in self.allowed_providers


# ---------------------------------------------------------------------------
# Store interface + YAML implementation
# ---------------------------------------------------------------------------

def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


class TeamStore(Protocol):
    def get_team_by_key(self, api_key: str) -> TeamConfig | None: ...


class YamlTeamStore:
    """
    Loads teams.yaml at startup. Expected format:

    teams:
      - name: search-team
        key_hash: "ab34..."          # sha256 of the raw key
        plan: premium
        allowed_providers: ["*"]
        rate_limit_rpm: 120
        monthly_budget_usd: 500
    """

    def __init__(self, path: str | Path = "teams.yaml"):
        #from enrichment import build_pipeline  # local import avoids cycle

        raw = yaml.safe_load(Path(path).read_text()) or {}
        self._by_hash: dict[str, TeamConfig] = {}
        for entry in raw.get("teams", []):
            key_hash = entry.pop("key_hash")
            team = TeamConfig(**entry)
            #team.pipeline = build_pipeline(team.enrichment)
            self._by_hash[key_hash] = team

    def get_team_by_key(self, api_key: str) -> TeamConfig | None:
        return self._by_hash.get(hash_key(api_key))


# ---------------------------------------------------------------------------
# CLI helper: generate a new key + its hash for pasting into teams.yaml
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "new-key":
        key = f"gw_live_{secrets.token_urlsafe(24)}"
        print(f"API key (give to team, shown once): {key}")
        print(f"key_hash (paste into teams.yaml):   {hash_key(key)}")
    else:
        print("Usage: python teams.py new-key")
