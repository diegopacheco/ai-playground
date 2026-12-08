import pytest

from postmortem.config import Engine, Settings
from postmortem.errors import Invalid


def test_oh_my_pi_is_the_default_engine() -> None:
    assert Settings.from_env({}).engine == Engine.OMP


def test_agents_sdk_claude_engine_is_the_fallback() -> None:
    assert Settings.from_env({"ENGINE": "claude"}).engine == Engine.CLAUDE


def test_unknown_engine_fails_at_startup() -> None:
    with pytest.raises(Invalid):
        Settings.from_env({"ENGINE": "openai"})
