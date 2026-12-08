from pathlib import Path
import json

from bench.domain import Fixture
from bench.errors import NotFound


class FixtureCatalog:
    def __init__(self, root: Path) -> None:
        self._root = root

    def all(self) -> list[Fixture]:
        return [self._load(d) for d in sorted(self._root.iterdir()) if (d / "fixture.json").is_file()]

    def get(self, fixture_id: str) -> Fixture:
        match = next((f for f in self.all() if f.id == fixture_id), None)
        if match is None:
            raise NotFound(f"unknown fixture {fixture_id}")
        return match

    def _load(self, folder: Path) -> Fixture:
        meta = json.loads((folder / "fixture.json").read_text(encoding="utf-8"))
        return Fixture(
            id=folder.name,
            title=str(meta["title"]),
            description=str(meta["description"]),
            bug=str(meta["bug"]),
            task=str(meta["task"]),
            path=folder / "project",
        )
