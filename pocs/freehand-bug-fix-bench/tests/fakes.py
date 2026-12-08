from pathlib import Path

from bench.config import ROOT
from bench.domain import BenchEvent, HarnessResult, Kind, Review, Step, Verdict, parse_verdict
from bench.fixtures import FixtureCatalog
from bench.harness import Emit
from bench.runs import RunStore
from bench.service import BenchService

FIXTURES = ROOT / "fixtures"


class EditingHarness:
    def __init__(self, edits: dict[str, tuple[str, str]]) -> None:
        self._edits = edits
        self.tasks: list[str] = []

    def fix(self, task: str, cwd: Path, emit: Emit) -> HarnessResult:
        self.tasks.append(task)
        for name, (old, new) in self._edits.items():
            target = cwd / name
            target.write_text(target.read_text().replace(old, new))
            emit(BenchEvent(Step.HARNESS, Kind.COMMAND, f"edit {name}"))
        return HarnessResult(status="ok", summary="done", model="fake", meter="")


class RecordingReviewer:
    def __init__(self, reply: str = "VERDICT: APPROVE") -> None:
        self._reply = reply
        self.seen: list[tuple[str, str, bool]] = []

    def review(self, bug: str, diff: str, tests_passed: bool) -> Review:
        self.seen.append((bug, diff, tests_passed))
        return Review(verdict=parse_verdict(self._reply), text=self._reply)


def service(harness: EditingHarness, reviewer: RecordingReviewer, workspaces: Path) -> tuple[BenchService, RunStore]:
    store = RunStore()
    return BenchService(FixtureCatalog(FIXTURES), store, harness, reviewer, workspaces, new_id=lambda: "run1"), store


LRU_FIX = {"cache.py": (
    "        return self._items.get(key)",
    "        if key not in self._items:\n            return None\n        self._items.move_to_end(key)\n        return self._items[key]",
)}

__all__ = ["EditingHarness", "RecordingReviewer", "service", "LRU_FIX", "Verdict"]
