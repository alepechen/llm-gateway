"""Loads and checks the settings for one run profile.

`python -m gateway.config --check` validates the file without starting the service.
"""

import os
import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
PROFILES = ("sim", "live")
RequestClass = Literal["classify", "chat", "longform"]


class ConfigError(Exception):
    pass


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Provider(Strict):
    base_url: str
    api_key_env: str | None  # the variable that holds the key, never the key
    fake: bool  # required, so that it cannot be forgotten


class Price(Strict):
    input_per_million: float = Field(ge=0)
    output_per_million: float = Field(ge=0)


class Limits(Strict):
    requests_per_minute: int | None = Field(None, gt=0)
    requests_per_day: int | None = Field(None, gt=0)
    tokens_per_minute: int | None = Field(None, gt=0)
    tokens_per_day: int | None = Field(None, gt=0)


class Model(Strict):
    provider: str
    model: str
    price: Price
    limits: Limits = Limits()


class ClassSettings(Strict):
    models: list[str] = Field(min_length=1)
    hedged: bool


class Tenant(Strict):
    key_env: str


class RequestLimits(Strict):
    max_input_bytes: int = Field(gt=0)
    bytes_per_token: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)


class Config(Strict):
    providers: dict[str, Provider]
    models: dict[str, Model]
    classes: dict[RequestClass, ClassSettings]
    tenants: dict[str, Tenant] = Field(min_length=1)
    features: list[str] = Field(min_length=1)
    request_limits: RequestLimits

    @model_validator(mode="after")
    def check_references(self) -> "Config":
        for name, model in self.models.items():
            if model.provider not in self.providers:
                raise ValueError(f"model {name}: unknown provider {model.provider}")
        if missing := {"classify", "chat", "longform"} - set(self.classes):
            raise ValueError(f"missing classes: {', '.join(sorted(missing))}")
        limits = self.request_limits
        largest = limits.max_input_bytes // limits.bytes_per_token
        largest += limits.max_output_tokens
        for class_name, settings in self.classes.items():
            for name in settings.models:
                if name not in self.models:
                    raise ValueError(f"class {class_name}: unknown model {name}")
                per_minute = self.models[name].limits.tokens_per_minute
                if per_minute is not None and largest > per_minute:
                    raise ValueError(
                        f"model {name} allows {per_minute} tokens per minute, "
                        f"but request_limits allow {largest} in one request"
                    )
        return self


def load_config(profile: str, directory: Path = CONFIG_DIR) -> Config:
    if profile not in PROFILES:
        raise ConfigError(f"GATEWAY_PROFILE must be sim or live, not {profile!r}")
    path = directory / f"{profile}.yaml"
    try:
        config = Config.model_validate(yaml.safe_load(path.read_text()))
    except (OSError, yaml.YAMLError, ValidationError) as error:
        raise ConfigError(f"invalid config {path}: {error}") from error
    if profile == "live":
        for class_name, settings in config.classes.items():
            for name in settings.models:
                if config.providers[config.models[name].provider].fake:
                    raise ConfigError(
                        f"live class {class_name} lists the fake provider "
                        f"model {name}; callers could get made-up answers"
                    )
    return config


def tenant_keys(config: Config) -> dict[str, str]:
    """Each tenant's gateway key, from the environment."""
    keys: dict[str, str] = {}
    for tenant, settings in config.tenants.items():
        key = os.environ.get(settings.key_env, "")
        if not key:
            raise ConfigError(f"tenant {tenant}: set {settings.key_env}")
        if key in keys.values():
            raise ConfigError(f"tenant {tenant}: its key is used by another tenant")
        keys[tenant] = key
    return keys


def current_profile() -> str:
    return os.environ.get("GATEWAY_PROFILE", "sim")


def main() -> int:
    if sys.argv[1:] != ["--check"]:
        print("usage: python -m gateway.config --check", file=sys.stderr)
        return 2
    profile = current_profile()
    try:
        config = load_config(profile)
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{profile} config is valid")
    needed = [t.key_env for t in config.tenants.values()]
    needed += [p.api_key_env for p in config.providers.values() if p.api_key_env]
    for name in needed:
        if not os.environ.get(name):
            print(f"note: {name} is not set in this shell")
    return 0


if __name__ == "__main__":
    sys.exit(main())
