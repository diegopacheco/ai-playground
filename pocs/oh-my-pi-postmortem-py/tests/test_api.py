import asyncio
import json

from fakes import INCIDENT, SETTINGS, FakeModel, service_with
from postmortem.api import create_app
from postmortem.log import Message


def call(method: str, path: str, body: bytes = b"", headers: list[tuple[bytes, bytes]] | None = None) -> tuple[int, dict[bytes, bytes], bytes]:
    app = create_app(service_with(FakeModel(lambda m, s, p: "# Postmortem")), SETTINGS)
    sent: list[Message] = []

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: Message) -> None:
        sent.append(message)

    scope = {"type": "http", "method": method, "path": path, "headers": headers or []}
    asyncio.run(app(scope, receive, send))
    return sent[0]["status"], dict(sent[0]["headers"]), sent[1]["body"]


def test_post_run_returns_202_with_the_run_and_its_four_agents() -> None:
    status, _, body = call("POST", "/api/runs", json.dumps({"incident": INCIDENT}).encode())
    run = json.loads(body)
    assert status == 202
    assert [s["role"] for s in run["steps"]] == ["timeline", "root_cause", "actions", "editor"]


def test_invalid_input_maps_to_400_with_a_message() -> None:
    status, _, body = call("POST", "/api/runs", b"not json")
    assert status == 400
    assert json.loads(body)["error"] == "body must be JSON"


def test_unknown_run_maps_to_404() -> None:
    assert call("GET", "/api/runs/missing")[0] == 404


def test_agents_endpoint_tells_the_ui_which_model_each_agent_uses() -> None:
    agents = json.loads(call("GET", "/api/agents")[2])
    assert {a["role"]: a["model"] for a in agents} == {"timeline": "fast-m", "root_cause": "smart-m", "actions": "fast-m", "editor": "smart-m"}


def test_correlation_id_is_echoed_so_logs_can_be_followed() -> None:
    _, headers, _ = call("GET", "/api/agents", headers=[(b"x-correlation-id", b"abc123")])
    assert headers[b"x-correlation-id"] == b"abc123"


def test_index_page_is_served() -> None:
    status, headers, body = call("GET", "/")
    assert status == 200
    assert b"How it works" in body


def test_engine_endpoint_tells_the_ui_that_oh_my_pi_is_running() -> None:
    assert json.loads(call("GET", "/api/engine")[2]) == {"engine": "omp"}
