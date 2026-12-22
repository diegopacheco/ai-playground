import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

import pytest

REFUND = {
    "kind": "refund",
    "proposer": "refund-agent",
    "approver": None,
    "order": "O-1001",
    "amount": "120.00",
    "currency": "USD",
    "recipient": "ana",
}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def call(base: str, method: str, path: str, body: bytes | None = None) -> tuple[int, Any]:
    request = urllib.request.Request(base + path, data=body, method=method)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def wait_until_up(base: str, process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and process.poll() is None:
        try:
            call(base, "GET", "/api/health")
            return
        except urllib.error.URLError:
            time.sleep(0.1)
    raise RuntimeError("the server did not start")


@pytest.fixture(scope="module")
def server() -> Iterator[str]:
    port = free_port()
    command = [sys.executable, "-m", "granian", "--interface", "asgi", "--factory", "--port", str(port)]
    process = subprocess.Popen([*command, "ontology_gate.server:create_app"])
    try:
        base = f"http://127.0.0.1:{port}"
        wait_until_up(base, process)
        yield base
    finally:
        process.terminate()
        process.wait(timeout=20)


@pytest.fixture
def api(server: str) -> str:
    call(server, "POST", "/api/reset")
    return server


def test_a_double_refund_over_http_is_blocked_with_the_rule_name(api: str) -> None:
    body = json.dumps(REFUND).encode()
    _, first = call(api, "POST", "/api/actions/execute", body)
    status, second = call(api, "POST", "/api/actions/execute", body)

    assert status == 200
    assert first["executed"] is True
    assert second["executed"] is False
    assert [rule["rule"] for rule in second["verdict"]["rules"] if not rule["passed"]] == ["refund-once"]


def test_money_travels_as_text_so_no_client_rounds_it(api: str) -> None:
    _, shop = call(api, "GET", "/api/shop")

    assert shop["refund_limit"] == "500.00"
    assert [order["total"] for order in shop["orders"]] == ["120.00", "80.00", "60.00", "900.00", "45.50"]


def test_all_scenarios_and_lint_checks_pass_through_the_api(api: str) -> None:
    _, scenarios = call(api, "POST", "/api/scenarios/run")
    _, lint = call(api, "GET", "/api/lint")

    assert [item["as_expected"] for item in scenarios] == [True] * 19
    assert [item["problems"] for item in lint] == [[]] * 8


def test_the_ontology_endpoint_exposes_every_rule_with_its_source(api: str) -> None:
    _, ontology = call(api, "GET", "/api/ontology")

    assert len(ontology["rules"]) == 14
    assert all("sh:targetClass" in rule["source"] for rule in ontology["rules"])


@pytest.mark.parametrize(
    ("method", "path", "body", "status"),
    [
        ("POST", "/api/actions/verify", b"{", 400),
        ("POST", "/api/actions/verify", b'{"kind":"teleport"}', 400),
        ("POST", "/api/actions/verify", b"x" * 10_001, 400),
        ("GET", "/api/nothing", None, 404),
        ("GET", "/api/reset", None, 405),
    ],
    ids=["broken-json", "unknown-kind", "too-large", "unknown-path", "wrong-method"],
)
def test_bad_requests_get_a_client_error(api: str, method: str, path: str, body: bytes | None, status: int) -> None:
    code, payload = call(api, method, path, body)

    assert code == status
    assert payload["error"]
