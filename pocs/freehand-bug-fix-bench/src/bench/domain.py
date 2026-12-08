from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class Step(StrEnum):
    WORKSPACE = "workspace"
    BASELINE = "baseline"
    HARNESS = "harness"
    VERIFY = "verify"
    DIFF = "diff"
    REVIEW = "review"


class Kind(StrEnum):
    STEP_START = "step_start"
    STEP_END = "step_end"
    INFO = "info"
    COMMAND = "command"
    OUTPUT = "output"
    TEXT = "text"
    METER = "meter"
    ERROR = "error"
    FINISHED = "finished"


class RunStatus(StrEnum):
    RUNNING = "running"
    FIXED = "fixed"
    NOT_FIXED = "not_fixed"
    ERROR = "error"


class Verdict(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Fixture:
    id: str
    title: str
    description: str
    bug: str
    task: str
    path: Path


@dataclass(frozen=True, slots=True)
class BenchEvent:
    step: Step
    kind: Kind
    message: str


@dataclass(frozen=True, slots=True)
class TestOutcome:
    passed: bool
    output: str


@dataclass(frozen=True, slots=True)
class HarnessResult:
    status: str
    summary: str
    model: str
    meter: str


@dataclass(frozen=True, slots=True)
class Review:
    verdict: Verdict
    text: str


def parse_verdict(text: str) -> Verdict:
    for line in text.splitlines():
        head = line.strip().upper()
        if head.startswith("VERDICT:"):
            word = head.removeprefix("VERDICT:").strip()
            if word.startswith("APPROVE"):
                return Verdict.APPROVE
            if word.startswith("REJECT"):
                return Verdict.REJECT
    return Verdict.UNKNOWN


def final_status(outcome: TestOutcome) -> RunStatus:
    return RunStatus.FIXED if outcome.passed else RunStatus.NOT_FIXED
