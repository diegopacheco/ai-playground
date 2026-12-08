from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Protocol
import json

from bench import shell
from bench.domain import BenchEvent, HarnessResult, Kind, Step
from bench.errors import ToolFailed

Emit = Callable[[BenchEvent], None]


class Harness(Protocol):
    def fix(self, task: str, cwd: Path, emit: Emit) -> HarnessResult: ...


def meter(usage: object) -> str:
    if not isinstance(usage, dict):
        return ""
    parts = [f"{k}={v}" for k, v in usage.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool)]
    return " ".join(parts)


def command_of(args: object) -> str:
    if isinstance(args, dict):
        value = args.get("command") or args.get("cmd")
        if isinstance(value, str):
            return value
    return json.dumps(args)


def clip(text: str, limit: int = 1200) -> str:
    return text if len(text) <= limit else f"{text[:limit]}\n... ({len(text) - limit} more chars)"


def translate(event: dict[str, object]) -> BenchEvent | None:
    match event.get("type"):
        case "session":
            return BenchEvent(Step.HARNESS, Kind.INFO, f"session {event.get('id')} (freehand {event.get('version')})")
        case "model_call":
            return BenchEvent(Step.HARNESS, Kind.INFO, f"model call, turn {event.get('turn')}")
        case "text":
            return BenchEvent(Step.HARNESS, Kind.TEXT, str(event.get("delta", "")))
        case "tool_start":
            return BenchEvent(Step.HARNESS, Kind.COMMAND, command_of(event.get("args")))
        case "tool_end":
            return BenchEvent(Step.HARNESS, Kind.OUTPUT, clip(str(event.get("result", ""))))
        case "context_edit":
            return BenchEvent(Step.HARNESS, Kind.INFO, "the model edited its own context")
        case "retry":
            return BenchEvent(Step.HARNESS, Kind.INFO, f"retry: {event.get('reason')}")
        case "result":
            return BenchEvent(Step.HARNESS, Kind.METER, meter(event.get("usage")))
        case _:
            return None


def result_of(event: dict[str, object]) -> HarnessResult:
    return HarnessResult(
        status=str(event.get("status", "")),
        summary=str(event.get("summary", "")),
        model=str(event.get("model", "")),
        meter=meter(event.get("usage")),
    )


def checked(result: HarnessResult) -> HarnessResult:
    if result.status == "error":
        raise ToolFailed(f"freehand failed: {result.summary}")
    return result


def consume(lines: Iterable[str], emit: Emit) -> HarnessResult | None:
    result: HarnessResult | None = None
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        translated = translate(event)
        if translated is not None:
            emit(translated)
        if event.get("type") == "result":
            result = result_of(event)
    return result


class FreehandHarness:
    def __init__(self, binary: str, model: str | None, timeout_s: int) -> None:
        self._binary = binary
        self._model = model
        self._timeout_s = timeout_s

    def command(self, task: str) -> list[str]:
        model = ["--model", self._model] if self._model else []
        return [self._binary, "-p", task, "--json", *model]

    def fix(self, task: str, cwd: Path, emit: Emit) -> HarnessResult:
        try:
            process = shell.spawn(self.command(task), cwd)
        except FileNotFoundError as e:
            raise ToolFailed("freehand is not installed, run scripts/setup.sh") from e
        assert process.stdout is not None and process.stderr is not None
        result = consume(process.stdout, emit)
        process.wait(timeout=self._timeout_s)
        if result is None:
            raise ToolFailed(f"freehand ended with code {process.returncode}: {process.stderr.read().strip()}")
        return checked(result)
