import threading
from collections.abc import Callable

from postmortem.config import Engine, Settings
from postmortem.errors import AgentFailed
from postmortem.repo import InMemoryRunRepository
from postmortem.service import PostmortemService

SETTINGS = Settings(port=0, engine=Engine.OMP, omp_binary="omp", fast_model="fast-m", smart_model="smart-m", timeout_seconds=5)
INCIDENT = "14:02 deploy started, 14:09 latency alert fired, 14:33 rollback done, users saw 503 errors"


class FakeModel:
    def __init__(self, reply: Callable[[str, str, str], str]) -> None:
        self._reply = reply
        self.calls: list[tuple[str, str, str]] = []
        self._lock = threading.Lock()

    def complete(self, model: str, system: str, prompt: str) -> str:
        with self._lock:
            self.calls.append((model, system, prompt))
        return self._reply(model, system, prompt)


def fail_when(word: str) -> Callable[[str, str, str], str]:
    def reply(model: str, system: str, prompt: str) -> str:
        if word in system:
            raise AgentFailed("boom")
        return f"report from {system[:20]}"
    return reply


def service_with(model: FakeModel) -> PostmortemService:
    counter = iter(range(1000))
    return PostmortemService(model, InMemoryRunRepository(), SETTINGS, lambda: f"run{next(counter)}", lambda task: task())
