from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True)
class Settings:
    ontology_dir: Path

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        return cls(ontology_dir=Path(env.get("ONTOLOGY_DIR", str(PROJECT_ROOT / "ontology"))))
