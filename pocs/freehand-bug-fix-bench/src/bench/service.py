from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
import threading
import uuid

from bench import log
from bench.domain import BenchEvent, Fixture, Kind, RunStatus, Step, final_status
from bench.errors import AppError, FixtureBroken
from bench.fixtures import FixtureCatalog
from bench.harness import Harness
from bench.reviewer import Reviewer
from bench.runs import Run, RunStore
from bench.workspace import Workspace

logger = log.get(__name__)


class BenchService:
    def __init__(
        self, catalog: FixtureCatalog, store: RunStore, harness: Harness, reviewer: Reviewer,
        workspaces: Path, new_id: Callable[[], str] = lambda: uuid.uuid4().hex[:12],
    ) -> None:
        self._catalog = catalog
        self._store = store
        self._harness = harness
        self._reviewer = reviewer
        self._workspaces = workspaces
        self._new_id = new_id

    def fixtures(self) -> list[Fixture]:
        return self._catalog.all()

    def start(self, fixture_id: str) -> Run:
        fixture = self._catalog.get(fixture_id)
        run = Run(id=self._new_id(), fixture_id=fixture.id)
        self._store.add(run)
        threading.Thread(target=self.execute, args=(run.id, fixture), daemon=True).start()
        return run

    def execute(self, run_id: str, fixture: Fixture) -> None:
        def emit(event: BenchEvent) -> None:
            self._store.append(run_id, event)

        try:
            status = self._pipeline(run_id, fixture, emit)
        except AppError as e:
            logger.warning("run failed run=%s error=%s", run_id, e)
            emit(BenchEvent(Step.REVIEW, Kind.ERROR, str(e)))
            status = RunStatus.ERROR
        emit(BenchEvent(Step.REVIEW, Kind.FINISHED, status.value))
        self._store.finish(run_id, status)

    def _pipeline(self, run_id: str, fixture: Fixture, emit: Callable[[BenchEvent], None]) -> RunStatus:
        emit(BenchEvent(Step.WORKSPACE, Kind.STEP_START, "copy the broken project into a fresh git repo"))
        self._workspaces.mkdir(parents=True, exist_ok=True)
        workspace = Workspace.create(fixture, self._workspaces, run_id)
        emit(BenchEvent(Step.WORKSPACE, Kind.STEP_END, str(workspace.path.name)))

        emit(BenchEvent(Step.BASELINE, Kind.STEP_START, "run the tests before the agent touches anything"))
        before = workspace.run_tests()
        emit(BenchEvent(Step.BASELINE, Kind.OUTPUT, before.output))
        if before.passed:
            raise FixtureBroken(f"fixture {fixture.id} already passes its tests, nothing to fix")
        emit(BenchEvent(Step.BASELINE, Kind.STEP_END, "tests fail as expected"))

        emit(BenchEvent(Step.HARNESS, Kind.STEP_START, f"freehand -p: {fixture.task}"))
        result = self._harness.fix(fixture.task, workspace.path, lambda e: emit(replace(e, message=workspace.scrub(e.message))))
        emit(BenchEvent(Step.HARNESS, Kind.STEP_END, f"{result.status} on {result.model}: {result.summary}"))

        emit(BenchEvent(Step.VERIFY, Kind.STEP_START, "put back the original tests, then run them"))
        touched = workspace.touched_tests()
        if touched:
            emit(BenchEvent(Step.VERIFY, Kind.INFO, f"agent changed test files, restored: {', '.join(touched)}"))
        workspace.restore_tests()
        after = workspace.run_tests()
        emit(BenchEvent(Step.VERIFY, Kind.OUTPUT, after.output))
        emit(BenchEvent(Step.VERIFY, Kind.STEP_END, "tests pass" if after.passed else "tests still fail"))

        emit(BenchEvent(Step.DIFF, Kind.STEP_START, "collect what the agent changed"))
        diff = workspace.diff()
        emit(BenchEvent(Step.DIFF, Kind.OUTPUT, diff or "(no changes)"))
        emit(BenchEvent(Step.DIFF, Kind.STEP_END, f"{len(diff.splitlines())} diff lines"))

        emit(BenchEvent(Step.REVIEW, Kind.STEP_START, "Claude reviews the diff through agents-sdks"))
        review = self._reviewer.review(fixture.bug, diff, after.passed)
        emit(BenchEvent(Step.REVIEW, Kind.OUTPUT, review.text))
        emit(BenchEvent(Step.REVIEW, Kind.STEP_END, review.verdict.value))
        return final_status(after)
