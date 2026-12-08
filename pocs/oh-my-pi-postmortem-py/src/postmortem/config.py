from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from postmortem.errors import Invalid


class Engine(StrEnum):
    OMP = "omp"
    CLAUDE = "claude"


@dataclass(frozen=True, slots=True)
class Settings:
    port: int
    engine: Engine
    omp_binary: str
    fast_model: str
    smart_model: str
    timeout_seconds: int

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Settings":
        engine = env.get("ENGINE", Engine.OMP.value)
        if engine not in Engine:
            raise Invalid(f"ENGINE must be one of {[e.value for e in Engine]}, got {engine}")
        return cls(
            port=int(env.get("PORT", "8097")),
            engine=Engine(engine),
            omp_binary=env.get("OMP_BINARY", "omp"),
            fast_model=env.get("FAST_MODEL", "haiku"),
            smart_model=env.get("SMART_MODEL", "sonnet"),
            timeout_seconds=int(env.get("AGENT_TIMEOUT_SECONDS", "180")),
        )
