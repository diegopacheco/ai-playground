from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Settings:
    port: int
    fast_model: str
    smart_model: str
    timeout_seconds: int

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Settings":
        return cls(
            port=int(env.get("PORT", "8097")),
            fast_model=env.get("FAST_MODEL", "haiku"),
            smart_model=env.get("SMART_MODEL", "sonnet"),
            timeout_seconds=int(env.get("AGENT_TIMEOUT_SECONDS", "180")),
        )
