from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class Settings:
    port: int
    fixtures_dir: Path
    web_dir: Path
    workspaces_dir: Path
    freehand_bin: str
    freehand_model: str | None
    freehand_timeout_s: int
    reviewer_model: str

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Settings":
        return cls(
            port=int(env.get("BENCH_PORT", "8790")),
            fixtures_dir=Path(env.get("BENCH_FIXTURES_DIR", str(ROOT / "fixtures"))),
            web_dir=ROOT / "web",
            workspaces_dir=Path(env.get("BENCH_WORKSPACES_DIR", str(Path(tempfile.gettempdir()) / "freehand-bench"))),
            freehand_bin=env.get("FREEHAND_BIN", "freehand"),
            freehand_model=env.get("FREEHAND_MODEL") or None,
            freehand_timeout_s=int(env.get("FREEHAND_TIMEOUT_S", "900")),
            reviewer_model=env.get("REVIEWER_MODEL", "claude-opus-5-5"),
        )
