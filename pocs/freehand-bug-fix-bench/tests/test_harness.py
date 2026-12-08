from bench.domain import Kind
import pytest

from bench.errors import ToolFailed
from bench.harness import FreehandHarness, checked, consume, translate

STREAM = [
    '{"type": "session", "schema": 1, "id": "s1", "version": "0.1.3"}',
    '{"type": "model_call", "turn": 1}',
    '{"type": "tool_start", "name": "bash", "args": {"command": "python3 -m unittest", "timeout": 60}}',
    '{"type": "tool_end", "name": "bash", "result": "FAILED (failures=1)"}',
    'not json noise on stdout',
    '{"type": "text", "delta": "Fixed get()."}',
    '{"type": "unknown_future_event", "x": 1}',
    '{"type": "result", "status": "ok", "summary": "fixed", "model": "gpt-6-astra", "usage": {"input_tokens": 900, "cost": 0.01}}',
]


def test_stream_becomes_events_the_ui_can_explain():
    seen = []
    result = consume(STREAM, seen.append)
    assert [e.kind for e in seen] == [Kind.INFO, Kind.INFO, Kind.COMMAND, Kind.OUTPUT, Kind.TEXT, Kind.METER]
    assert seen[2].message == "python3 -m unittest"
    assert result is not None and result.model == "gpt-6-astra"
    assert "input_tokens=900" in result.meter


def test_missing_result_line_means_no_result():
    assert consume(STREAM[:4], lambda e: None) is None


def test_freehand_error_result_stops_the_run_instead_of_reviewing_nothing():
    result = consume(['{"type": "result", "status": "error", "summary": "Not signed in"}'], lambda e: None)
    assert result is not None
    with pytest.raises(ToolFailed, match="Not signed in"):
        checked(result)


def test_long_command_output_is_clipped_so_the_ui_stays_readable():
    event = translate({"type": "tool_end", "result": "x" * 5000})
    assert event is not None and len(event.message) < 1300


def test_command_asks_for_json_events_and_only_pins_a_model_when_configured():
    assert FreehandHarness("freehand", None, 10).command("fix") == ["freehand", "-p", "fix", "--json"]
    assert FreehandHarness("freehand", "gpt-6-astra", 10).command("fix")[-2:] == ["--model", "gpt-6-astra"]
