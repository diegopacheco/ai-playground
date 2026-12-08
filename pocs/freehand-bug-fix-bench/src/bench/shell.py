from dataclasses import dataclass
from pathlib import Path
import subprocess

from agent_sdk import command_environment


@dataclass(frozen=True, slots=True)
class Completed:
    code: int
    output: str


def run(command: list[str], cwd: Path, timeout_s: int = 120) -> Completed:
    result = subprocess.run(
        command, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
        check=False, timeout=timeout_s, env=command_environment(command[0]),
    )
    return Completed(code=result.returncode, output=(result.stdout + result.stderr).strip())


def spawn(command: list[str], cwd: Path) -> subprocess.Popen[str]:
    return subprocess.Popen(
        command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=command_environment(command[0]),
    )
