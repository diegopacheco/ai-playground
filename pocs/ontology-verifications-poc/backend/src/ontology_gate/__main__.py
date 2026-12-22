import argparse
import os
import sys

from ontology_gate import lint, vocabulary
from ontology_gate.config import Settings
from ontology_gate.server import create_service


def main() -> int:
    parser = argparse.ArgumentParser(prog="ontology-gate", description="Checks agent actions against an ontology")
    parser.add_argument("command", choices=["lint", "scenarios"], help="lint the ontology or run every scenario")
    settings = Settings.from_env(os.environ)
    match parser.parse_args().command:
        case "lint":
            return _lint(settings)
        case _:
            return _scenarios(settings)


def _lint(settings: Settings) -> int:
    results = lint.run(vocabulary.load(settings.ontology_dir))
    for result in results:
        _line("PASS" if result.passed() else "FAIL", result.check, f"{result.checked} checked")
        for problem in result.problems:
            _line("", problem.subject, problem.message)
    failed = sum(not result.passed() for result in results)
    _line("", "total", f"{len(results)} checks, {failed} failed")
    return 1 if failed or not results else 0


def _scenarios(settings: Settings) -> int:
    results = create_service(settings).run_scenarios()
    for result in results:
        verdict = "ALLOWED" if result.verdict.allowed else "BLOCKED"
        detail = f"{verdict} {' '.join(result.verdict.violated())}".strip()
        _line("PASS" if result.as_expected else "FAIL", result.scenario.id, detail)
    failed = sum(not result.as_expected for result in results)
    _line("", "total", f"{len(results)} scenarios, {failed} failed")
    return 1 if failed or not results else 0


def _line(state: str, subject: str, detail: str) -> None:
    sys.stdout.write(f"{state:<5} {subject:<26} {detail}\n")


if __name__ == "__main__":
    sys.exit(main())
