from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Settings:
    service: str
    host: str
    port: int

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Settings":
        return cls(
            service=env.get("SEATBOOK_SERVICE", "seatbook"),
            host=env.get("SEATBOOK_HOST", "127.0.0.1"),
            port=int(env.get("SEATBOOK_PORT", "8091")),
        )
