import threading

import pytest

from fakes import INCIDENT, SETTINGS, FakeModel, fail_when, service_with
from postmortem.agents import BY_ROLE
from postmortem.domain import Role, RunState, StepState
from postmortem.errors import Invalid, NotFound


def test_analysts_run_in_parallel_so_a_run_costs_one_slow_call_not_three() -> None:
    barrier = threading.Barrier(3, timeout=3)

    def reply(model: str, system: str, prompt: str) -> str:
        if system != BY_ROLE[Role.EDITOR].system:
            barrier.wait()
        return "ok"

    service = service_with(FakeModel(reply))
    run = service.get(service.start(INCIDENT).id)
    assert run.state == RunState.DONE
    assert all(step.state == StepState.DONE for step in run.steps)


def test_editor_reads_the_notes_and_every_analyst_report() -> None:
    model = FakeModel(lambda m, s, p: "EDITED" if s == BY_ROLE[Role.EDITOR].system else f"REPORT-{s[:12]}")
    service = service_with(model)
    run = service.get(service.start(INCIDENT).id)
    editor_prompt = next(p for _, s, p in model.calls if s == BY_ROLE[Role.EDITOR].system)
    assert INCIDENT in editor_prompt
    for role in (Role.TIMELINE, Role.ROOT_CAUSE, Role.ACTIONS):
        assert f'agent="{role.value}"' in editor_prompt
        assert f"REPORT-{BY_ROLE[role].system[:12]}" in editor_prompt
    assert run.state == RunState.DONE
    assert run.postmortem() == "EDITED"


def test_a_failed_analyst_skips_the_editor_so_no_postmortem_is_built_on_a_missing_report() -> None:
    model = FakeModel(fail_when("5 Whys"))
    service = service_with(model)
    run = service.get(service.start(INCIDENT).id)
    assert run.state == RunState.FAILED
    assert run.step(Role.ROOT_CAUSE).state == StepState.FAILED
    assert run.step(Role.EDITOR).state == StepState.SKIPPED
    assert run.postmortem() == ""
    assert all(s != BY_ROLE[Role.EDITOR].system for _, s, _ in model.calls)


def test_a_crash_outside_the_agent_marks_the_run_failed_instead_of_running_forever() -> None:
    def reply(model: str, system: str, prompt: str) -> str:
        raise RuntimeError("unexpected")

    service = service_with(FakeModel(reply))
    with pytest.raises(RuntimeError):
        service.start(INCIDENT)
    assert service.get("run0").state == RunState.FAILED


def test_cheap_agents_use_the_fast_model_and_reasoning_agents_use_the_smart_model() -> None:
    model = FakeModel(lambda m, s, p: "ok")
    service_with(model).start(INCIDENT)
    used = {s: m for m, s, _ in model.calls}
    assert used[BY_ROLE[Role.TIMELINE].system] == SETTINGS.fast_model
    assert used[BY_ROLE[Role.ACTIONS].system] == SETTINGS.fast_model
    assert used[BY_ROLE[Role.ROOT_CAUSE].system] == SETTINGS.smart_model
    assert used[BY_ROLE[Role.EDITOR].system] == SETTINGS.smart_model


@pytest.mark.parametrize("incident", ["", "   ", "too short", 42, "x" * 20001])
def test_bad_input_is_rejected_before_any_agent_spends_quota(incident: object) -> None:
    model = FakeModel(lambda m, s, p: "ok")
    with pytest.raises(Invalid):
        service_with(model).start(incident)
    assert model.calls == []


def test_unknown_run_is_not_found() -> None:
    with pytest.raises(NotFound):
        service_with(FakeModel(lambda m, s, p: "ok")).get("nope")
