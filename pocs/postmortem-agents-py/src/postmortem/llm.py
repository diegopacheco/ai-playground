import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from agent_sdk import ClaudeCodeAgent, command_environment

from postmortem.errors import AgentFailed

ProcessCall = Callable[[list[str], Path, dict[str, str], int], subprocess.CompletedProcess[str]]

API_KEY_VARIABLES: tuple[str, ...] = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
NO_MCP = json.dumps({"mcpServers": {}})


class LanguageModel(Protocol):
    def complete(self, model: str, system: str, prompt: str) -> str: ...


def run_process(command: list[str], cwd: Path, env: dict[str, str], timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False, timeout=timeout)


def subscription_env(command: str) -> dict[str, str]:
    env = command_environment(command)
    return {key: value for key, value in env.items() if key not in API_KEY_VARIABLES}


def isolation_args(system: str) -> list[str]:
    return [
        "--output-format", "text",
        "--tools", "",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--mcp-config", NO_MCP,
        "--setting-sources", "project",
        "--system-prompt", system,
    ]


class IsolatedRunner:
    def __init__(self, timeout: int, process: ProcessCall = run_process) -> None:
        self._timeout = timeout
        self._process = process

    def __call__(self, command: list[str]) -> str:
        with tempfile.TemporaryDirectory(prefix="postmortem-") as empty:
            try:
                result = self._process(command, Path(empty), subscription_env(command[0]), self._timeout)
            except subprocess.TimeoutExpired as e:
                raise AgentFailed(f"agent timed out after {self._timeout}s") from e
        if result.returncode != 0:
            raise AgentFailed(f"agent exited {result.returncode}: {(result.stderr or result.stdout).strip()[:400]}")
        text = result.stdout.strip()
        if not text:
            raise AgentFailed("agent returned no text")
        return text


class ClaudeSubscriptionModel:
    def __init__(self, runner: IsolatedRunner) -> None:
        self._agent = ClaudeCodeAgent(runner)

    def complete(self, model: str, system: str, prompt: str) -> str:
        return self._agent.call(model, prompt, isolation_args(system))
