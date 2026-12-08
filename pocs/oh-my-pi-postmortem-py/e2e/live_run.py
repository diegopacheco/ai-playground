import json
import sys
import time
import urllib.request

INCIDENT = """09:00 deploy of search-api v4.2 with a new index mapping
09:04 alert: search error rate 22 percent
09:06 on call sees "mapping conflict" errors in search-api logs
09:15 rollback to v4.1, errors stop at 09:19
Cause: the new mapping was never applied to the prod cluster before the deploy."""


def request(url: str, body: dict[str, str] | None = None) -> dict[str, object]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.load(response)


def main(base: str) -> int:
    run = request(f"{base}/api/runs", {"incident": INCIDENT})
    deadline = time.monotonic() + 300
    while run["state"] == "running" and time.monotonic() < deadline:
        time.sleep(2)
        run = request(f"{base}/api/runs/{run['id']}")
    steps = run["steps"]
    assert isinstance(steps, list)
    for step in steps:
        sys.stdout.write(f"{step['role']:<11} {step['state']:<8} {step['model']:<8} {step['seconds']}s\n")
    postmortem = str(run["postmortem"])
    if run["state"] != "done" or "search" not in postmortem.lower():
        sys.stderr.write(f"e2e failed: state={run['state']}\n")
        return 1
    sys.stdout.write(f"postmortem has {len(postmortem)} chars\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
