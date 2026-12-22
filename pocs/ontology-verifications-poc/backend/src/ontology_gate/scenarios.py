import json
from dataclasses import dataclass
from pathlib import Path

from ontology_gate.gate import Verdict
from ontology_gate.proposal import Proposal, parse


@dataclass(frozen=True, slots=True)
class Scenario:
    id: str
    title: str
    proposal: Proposal
    violates: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    scenario: Scenario
    verdict: Verdict
    as_expected: bool


def load(path: Path) -> tuple[Scenario, ...]:
    return tuple(
        Scenario(item["id"], item["title"], parse(item["proposal"]), tuple(item["violates"]))
        for item in json.loads(path.read_text())
    )
