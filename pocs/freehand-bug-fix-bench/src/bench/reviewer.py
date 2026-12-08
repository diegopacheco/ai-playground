from pathlib import Path
from typing import Protocol
import subprocess
import tempfile

from agent_sdk import ClaudeCodeAgent, command_environment

from bench.domain import Review, parse_verdict
from bench.errors import ToolFailed

SYSTEM = (
    "You review a patch written by another coding agent. Reply with a first line 'VERDICT: APPROVE' or "
    "'VERDICT: REJECT', then at most 4 short bullet lines: is the fix correct, is it minimal, any risk."
)

ISOLATION = [
    "--output-format", "text", "--tools", "", "--no-session-persistence", "--strict-mcp-config",
    "--mcp-config", '{"mcpServers":{}}', "--setting-sources", "project", "--system-prompt", SYSTEM,
]


class Reviewer(Protocol):
    def review(self, bug: str, diff: str, tests_passed: bool) -> Review: ...


def review_prompt(bug: str, diff: str, tests_passed: bool) -> str:
    state = "pass" if tests_passed else "still fail"
    return f"The reported bug: {bug}\nAfter the patch the original tests {state}.\n\nThe patch:\n{diff}"


def isolated_runner(command: list[str]) -> str:
    with tempfile.TemporaryDirectory(prefix="bench-review-") as empty:
        result = subprocess.run(
            command, cwd=Path(empty), stdin=subprocess.DEVNULL, capture_output=True, text=True,
            check=False, timeout=300, env=command_environment(command[0]),
        )
    if result.returncode != 0:
        raise ToolFailed(f"claude failed: {(result.stderr or result.stdout).strip()}")
    return result.stdout


class ClaudeReviewer:
    def __init__(self, model: str, agent: ClaudeCodeAgent | None = None) -> None:
        self._model = model
        self._agent = agent or ClaudeCodeAgent(isolated_runner)

    def review(self, bug: str, diff: str, tests_passed: bool) -> Review:
        text = self._agent.call(self._model, review_prompt(bug, diff, tests_passed), ISOLATION).strip()
        return Review(verdict=parse_verdict(text), text=text)
