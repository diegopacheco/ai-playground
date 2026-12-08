import json
import sys
from pathlib import Path

import pytest

from postmortem.errors import AgentFailed
from postmortem.omp import OmpRpcModel

FAKE = Path(__file__).parent / "fake_omp.py"


@pytest.fixture
def fake_omp(tmp_path: Path) -> str:
    launcher = tmp_path / "omp"
    launcher.write_text(f"#!/bin/sh\nexec {sys.executable} {FAKE} \"$@\"\n")
    launcher.chmod(0o755)
    return str(launcher)


def ask(binary: str, timeout: int = 10) -> dict[str, object]:
    return json.loads(OmpRpcModel(binary, timeout).complete("haiku", "be a scribe", "the notes"))


def test_answer_comes_from_the_rpc_conversation_after_the_matching_prompt_result(fake_omp: str) -> None:
    reply = ask(fake_omp)
    assert reply["prompt"] == "the notes"


def test_omp_runs_as_a_plain_model_with_no_tools_context_files_or_extensions(fake_omp: str) -> None:
    argv = ask(fake_omp)["argv"]
    assert isinstance(argv, list)
    assert argv[argv.index("--mode") + 1] == "rpc"
    assert argv[argv.index("--model") + 1] == "haiku"
    assert argv[argv.index("--system-prompt") + 1] == "be a scribe"
    for flag in ("--no-tools", "--no-extensions", "--no-skills", "--no-rules", "--no-context-files", "--no-session"):
        assert flag in argv


def test_omp_runs_in_an_empty_folder_without_api_keys_so_the_oauth_subscription_is_used(fake_omp: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-pass")
    reply = ask(fake_omp)
    assert reply["cwd_files"] == []
    assert reply["api_key"] is False


@pytest.mark.parametrize(("mode", "message"), [("error", "not logged in to anthropic"), ("empty", "no assistant text"), ("no-ready", "Could not restore model")])
def test_omp_failures_surface_the_reason(fake_omp: str, monkeypatch: pytest.MonkeyPatch, mode: str, message: str) -> None:
    monkeypatch.setenv("FAKE_OMP_MODE", mode)
    with pytest.raises(AgentFailed, match=message):
        ask(fake_omp)


def test_a_hung_omp_is_killed_at_the_timeout(fake_omp: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_OMP_MODE", "hang")
    with pytest.raises(AgentFailed, match="timed out after 1s"):
        ask(fake_omp, timeout=1)


def test_missing_omp_binary_says_how_to_fix_it() -> None:
    with pytest.raises(AgentFailed, match="install oh-my-pi"):
        ask("/nonexistent/omp")
