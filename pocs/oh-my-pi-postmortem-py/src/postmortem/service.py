import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from postmortem import log
from postmortem.agents import BY_ROLE, analyst_prompt, editor_prompt
from postmortem.config import Settings
from postmortem.domain import ANALYSTS, Role, Run, RunState, Step, StepState, validate_incident
from postmortem.errors import AppError, NotFound
from postmortem.llm import LanguageModel
from postmortem.repo import RunRepository

logger = log.get(__name__)

Submit = Callable[[Callable[[], None]], None]
Clock = Callable[[], float]


class PostmortemService:
    def __init__(self, model: LanguageModel, repo: RunRepository, settings: Settings, ids: Callable[[], str], submit: Submit, clock: Clock = time.monotonic) -> None:
        self._model = model
        self._repo = repo
        self._settings = settings
        self._ids = ids
        self._submit = submit
        self._clock = clock

    def start(self, incident: object) -> Run:
        text = validate_incident(incident)
        steps = tuple(Step(spec.role, spec.model(self._settings)) for spec in BY_ROLE.values())
        run = Run(self._ids(), RunState.RUNNING, steps)
        self._repo.save(run)
        logger.info("run started id=%s chars=%s", run.id, len(text))
        self._submit(lambda: self._execute_guarded(run.id, text))
        return run

    def get(self, run_id: str) -> Run:
        run = self._repo.get(run_id)
        if run is None:
            raise NotFound(f"run {run_id} not found")
        return run

    def execute(self, run_id: str, incident: str) -> Run:
        with ThreadPoolExecutor(max_workers=len(ANALYSTS)) as pool:
            done = list(pool.map(lambda role: self._run_step(run_id, role, analyst_prompt(incident)), ANALYSTS))
        if any(step.state == StepState.FAILED for step in done):
            self._repo.update(run_id, lambda r: r.with_step(Step(Role.EDITOR, r.step(Role.EDITOR).model, StepState.SKIPPED)))
            return self._finish(run_id, RunState.FAILED)
        reports = {step.role: step.output for step in done}
        editor = self._run_step(run_id, Role.EDITOR, editor_prompt(incident, reports))
        return self._finish(run_id, RunState.DONE if editor.state == StepState.DONE else RunState.FAILED)

    def _execute_guarded(self, run_id: str, incident: str) -> None:
        try:
            self.execute(run_id, incident)
        except Exception:
            logger.exception("run crashed id=%s", run_id)
            self._repo.update(run_id, lambda r: r.finish(RunState.FAILED))
            raise

    def _run_step(self, run_id: str, role: Role, prompt: str) -> Step:
        spec = BY_ROLE[role]
        model = spec.model(self._settings)
        self._repo.update(run_id, lambda r: r.with_step(Step(role, model, StepState.RUNNING)))
        started = self._clock()
        try:
            output = self._model.complete(model, spec.system, prompt)
            step = Step(role, model, StepState.DONE, output, self._clock() - started)
        except AppError as e:
            logger.warning("agent failed run=%s role=%s error=%s", run_id, role.value, e)
            step = Step(role, model, StepState.FAILED, str(e), self._clock() - started)
        self._repo.update(run_id, lambda r: r.with_step(step))
        logger.info("agent finished run=%s role=%s state=%s seconds=%.1f", run_id, role.value, step.state.value, step.seconds)
        return step

    def _finish(self, run_id: str, state: RunState) -> Run:
        logger.info("run finished id=%s state=%s", run_id, state.value)
        return self._repo.update(run_id, lambda r: r.finish(state))
