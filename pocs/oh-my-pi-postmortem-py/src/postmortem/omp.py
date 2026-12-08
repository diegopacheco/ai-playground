import json
import subprocess
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import IO

from postmortem.errors import AgentFailed
from postmortem.llm import subscription_env

Frame = dict[str, object]
PROMPT_ID = "prompt-1"
TEXT_ID = "text-1"


def omp_command(binary: str, model: str, system: str) -> list[str]:
    return [
        binary,
        "--mode", "rpc",
        "--no-ui",
        "--no-session",
        "--no-tools",
        "--no-extensions",
        "--no-skills",
        "--no-rules",
        "--no-context-files",
        "--model", model,
        "--system-prompt", system,
    ]


def read_frame(stream: IO[str]) -> Frame:
    line = stream.readline()
    if not line:
        raise AgentFailed("omp closed stdout before answering")
    try:
        frame = json.loads(line)
    except json.JSONDecodeError as e:
        raise AgentFailed(f"omp sent a line that is not JSON: {line[:200]}") from e
    if not isinstance(frame, dict):
        raise AgentFailed("omp sent a frame that is not an object")
    return frame


def wait_for(stream: IO[str], match: Callable[[Frame], bool]) -> Frame:
    while True:
        frame = read_frame(stream)
        if match(frame):
            return frame


def send(stream: IO[str], frame: Frame) -> None:
    stream.write(json.dumps(frame) + "\n")
    stream.flush()


def prompt_error(result: Frame) -> str:
    error = result.get("error")
    if isinstance(error, dict):
        return str(error.get("message", error))
    return f"prompt ended with status {result.get('status')}"


def converse(stdin: IO[str], stdout: IO[str], prompt: str) -> str:
    wait_for(stdout, lambda f: f.get("type") == "ready")
    send(stdin, {"id": PROMPT_ID, "type": "prompt", "message": prompt})
    result = wait_for(stdout, lambda f: f.get("type") == "prompt_result" and f.get("id") == PROMPT_ID)
    if result.get("status") != "completed":
        raise AgentFailed(f"omp: {prompt_error(result)}")
    send(stdin, {"id": TEXT_ID, "type": "get_last_assistant_text"})
    response = wait_for(stdout, lambda f: f.get("type") == "response" and f.get("id") == TEXT_ID)
    data = response.get("data")
    text = data.get("text") if isinstance(data, dict) else None
    if not response.get("success") or not isinstance(text, str) or not text.strip():
        raise AgentFailed("omp returned no assistant text")
    return text.strip()


class OmpRpcModel:
    def __init__(self, binary: str, timeout: int) -> None:
        self._binary = binary
        self._timeout = timeout

    def complete(self, model: str, system: str, prompt: str) -> str:
        command = omp_command(self._binary, model, system)
        with tempfile.TemporaryDirectory(prefix="omp-postmortem-") as empty, tempfile.TemporaryFile("w+") as errors:
            try:
                process = subprocess.Popen(command, cwd=Path(empty), env=subscription_env(self._binary), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True)
            except FileNotFoundError as e:
                raise AgentFailed(f"{self._binary} not found, install oh-my-pi and run /login in omp") from e
            timer = threading.Timer(self._timeout, process.kill)
            timer.start()
            try:
                assert process.stdin is not None and process.stdout is not None
                return converse(process.stdin, process.stdout, prompt)
            except AgentFailed as e:
                errors.seek(0)
                detail = errors.read().strip()[-400:]
                reason = f"timed out after {self._timeout}s" if not timer.is_alive() else str(e)
                raise AgentFailed(f"{reason} {detail}".strip()) from e
            finally:
                timer.cancel()
                process.kill()
                process.wait()
