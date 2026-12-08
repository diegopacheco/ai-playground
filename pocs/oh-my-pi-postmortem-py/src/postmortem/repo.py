from collections.abc import Callable
from threading import Lock
from typing import Protocol

from postmortem.domain import Run


class RunRepository(Protocol):
    def save(self, run: Run) -> None: ...
    def get(self, run_id: str) -> Run | None: ...
    def update(self, run_id: str, change: Callable[[Run], Run]) -> Run: ...


class InMemoryRunRepository:
    def __init__(self) -> None:
        self._runs: dict[str, Run] = {}
        self._lock = Lock()

    def save(self, run: Run) -> None:
        with self._lock:
            self._runs[run.id] = run

    def get(self, run_id: str) -> Run | None:
        with self._lock:
            return self._runs.get(run_id)

    def update(self, run_id: str, change: Callable[[Run], Run]) -> Run:
        with self._lock:
            updated = change(self._runs[run_id])
            self._runs[run_id] = updated
            return updated
