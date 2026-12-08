from dataclasses import dataclass, field
import threading

from bench.domain import BenchEvent, RunStatus
from bench.errors import NotFound


@dataclass(slots=True)
class Run:
    id: str
    fixture_id: str
    status: RunStatus = RunStatus.RUNNING
    events: list[BenchEvent] = field(default_factory=list)


class RunStore:
    def __init__(self) -> None:
        self._runs: dict[str, Run] = {}
        self._lock = threading.Lock()

    def add(self, run: Run) -> None:
        with self._lock:
            self._runs[run.id] = run

    def get(self, run_id: str) -> Run:
        with self._lock:
            run = self._runs.get(run_id)
        if run is None:
            raise NotFound(f"unknown run {run_id}")
        return run

    def append(self, run_id: str, event: BenchEvent) -> None:
        with self._lock:
            self._runs[run_id].events.append(event)

    def finish(self, run_id: str, status: RunStatus) -> None:
        with self._lock:
            self._runs[run_id].status = status

    def since(self, run_id: str, index: int) -> tuple[list[BenchEvent], RunStatus]:
        with self._lock:
            run = self._runs[run_id]
            return list(run.events[index:]), run.status
