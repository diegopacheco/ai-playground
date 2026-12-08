from pathlib import Path
import getpass
import re
import shutil
import sys

from bench import shell
from bench.domain import Fixture, TestOutcome
from bench.errors import ToolFailed

TESTS = "tests"
CACHE = "__pycache__"
WORKSPACE_MARK = "<workspace>"
USER_MARK = "<user>"
GIT_ID = ["-c", "user.name=bench", "-c", "user.email=bench@localhost"]


class Workspace:
    def __init__(self, fixture: Fixture, path: Path) -> None:
        self._fixture = fixture
        self.path = path

    @classmethod
    def create(cls, fixture: Fixture, root: Path, run_id: str) -> "Workspace":
        path = root / run_id
        shutil.copytree(fixture.path, path, ignore=shutil.ignore_patterns(CACHE))
        (path / ".gitignore").write_text(f"{CACHE}/\n", encoding="utf-8")
        workspace = cls(fixture, path)
        workspace._git("init", "-q")
        workspace._git("add", "-A")
        workspace._git(*GIT_ID, "commit", "-q", "-m", "baseline")
        return workspace

    def run_tests(self) -> TestOutcome:
        done = shell.run([sys.executable, "-m", "unittest", "discover", "-s", TESTS, "-t", "."], self.path)
        return TestOutcome(passed=done.code == 0, output=self.scrub(done.output))

    def scrub(self, text: str) -> str:
        for form in sorted({str(self.path.resolve()), str(self.path)}, key=len, reverse=True):
            text = text.replace(form, WORKSPACE_MARK)
        return re.sub(rf"\b{re.escape(getpass.getuser())}\b", USER_MARK, text)

    def restore_tests(self) -> None:
        target = self.path / TESTS
        shutil.rmtree(target)
        shutil.copytree(self._fixture.path / TESTS, target, ignore=shutil.ignore_patterns(CACHE))

    def diff(self) -> str:
        self._git("add", "-A")
        return self._git("diff", "--cached")

    def touched_tests(self) -> list[str]:
        self._git("add", "-A")
        names = self._git("diff", "--cached", "--name-only").splitlines()
        return [n for n in names if n.startswith(f"{TESTS}/")]

    def _git(self, *args: str) -> str:
        done = shell.run(["git", *args], self.path)
        if done.code != 0:
            raise ToolFailed(f"git {args[0]} failed: {done.output}")
        return done.output
