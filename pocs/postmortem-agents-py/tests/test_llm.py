import subprocess
from pathlib import Path

import pytest

from postmortem.errors import AgentFailed
from postmortem.llm import ClaudeSubscriptionModel, IsolatedRunner


class Recorder:
    def __init__(self, returncode: int = 0, stdout: str = "answer", raise_timeout: bool = False) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.raise_timeout = raise_timeout
        self.command: list[str] = []
        self.cwd = Path()
        self.env: dict[str, str] = {}

    def __call__(self, command: list[str], cwd: Path, env: dict[str, str], timeout: int) -> subprocess.CompletedProcess[str]:
        self.command, self.cwd, self.env = command, cwd, env
        self.cwd_files = list(cwd.iterdir())
        if self.raise_timeout:
            raise subprocess.TimeoutExpired(command, timeout)
        return subprocess.CompletedProcess(command, self.returncode, self.stdout, "bad things")


def test_call_goes_through_claude_cli_with_the_model_and_prompt_last() -> None:
    process = Recorder()
    assert ClaudeSubscriptionModel(IsolatedRunner(5, process)).complete("haiku", "be terse", "notes") == "answer"
    assert process.command[:4] == ["claude", "-p", "--model", "haiku"]
    assert process.command[-1] == "notes"
    assert process.command[process.command.index("--system-prompt") + 1] == "be terse"


def test_cli_is_isolated_so_user_tools_mcp_and_claude_md_do_not_leak_into_answers() -> None:
    process = Recorder()
    ClaudeSubscriptionModel(IsolatedRunner(5, process)).complete("haiku", "s", "p")
    assert process.command[process.command.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in process.command
    assert "--no-session-persistence" in process.command
    assert process.cwd_files == []
    assert not process.cwd.exists()


def test_api_keys_are_stripped_so_the_subscription_login_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-pass")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
    process = Recorder()
    ClaudeSubscriptionModel(IsolatedRunner(5, process)).complete("haiku", "s", "p")
    assert "ANTHROPIC_API_KEY" not in process.env
    assert "ANTHROPIC_AUTH_TOKEN" not in process.env
    assert process.env["PATH"]


@pytest.mark.parametrize("process", [Recorder(returncode=1), Recorder(stdout="  "), Recorder(raise_timeout=True)])
def test_cli_failures_become_agent_failures(process: Recorder) -> None:
    with pytest.raises(AgentFailed):
        ClaudeSubscriptionModel(IsolatedRunner(5, process)).complete("haiku", "s", "p")
