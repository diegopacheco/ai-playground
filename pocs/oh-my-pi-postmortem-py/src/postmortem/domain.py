from dataclasses import dataclass, replace
from enum import StrEnum

from postmortem.errors import Invalid

MIN_INCIDENT_CHARS = 40
MAX_INCIDENT_CHARS = 20000


class Role(StrEnum):
    TIMELINE = "timeline"
    ROOT_CAUSE = "root_cause"
    ACTIONS = "actions"
    EDITOR = "editor"


ANALYSTS: tuple[Role, ...] = (Role.TIMELINE, Role.ROOT_CAUSE, Role.ACTIONS)


class StepState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class RunState(StrEnum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Step:
    role: Role
    model: str
    state: StepState = StepState.PENDING
    output: str = ""
    seconds: float = 0.0

    def to_json(self) -> dict[str, object]:
        return {"role": self.role.value, "model": self.model, "state": self.state.value, "output": self.output, "seconds": round(self.seconds, 1)}


@dataclass(frozen=True, slots=True)
class Run:
    id: str
    state: RunState
    steps: tuple[Step, ...]

    def step(self, role: Role) -> Step:
        return next(s for s in self.steps if s.role == role)

    def with_step(self, step: Step) -> "Run":
        return replace(self, steps=tuple(step if s.role == step.role else s for s in self.steps))

    def finish(self, state: RunState) -> "Run":
        return replace(self, state=state)

    def postmortem(self) -> str:
        editor = self.step(Role.EDITOR)
        return editor.output if editor.state == StepState.DONE else ""

    def to_json(self) -> dict[str, object]:
        return {"id": self.id, "state": self.state.value, "steps": [s.to_json() for s in self.steps], "postmortem": self.postmortem()}


def validate_incident(text: object) -> str:
    if not isinstance(text, str):
        raise Invalid("incident must be text")
    cleaned = text.strip()
    if len(cleaned) < MIN_INCIDENT_CHARS:
        raise Invalid(f"incident needs at least {MIN_INCIDENT_CHARS} characters")
    if len(cleaned) > MAX_INCIDENT_CHARS:
        raise Invalid(f"incident must have at most {MAX_INCIDENT_CHARS} characters")
    return cleaned
