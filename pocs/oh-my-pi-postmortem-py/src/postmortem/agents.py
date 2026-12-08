from dataclasses import dataclass
from enum import StrEnum

from postmortem.config import Settings
from postmortem.domain import Role


class Tier(StrEnum):
    FAST = "fast"
    SMART = "smart"


@dataclass(frozen=True, slots=True)
class AgentSpec:
    role: Role
    title: str
    tier: Tier
    purpose: str
    system: str

    def model(self, settings: Settings) -> str:
        match self.tier:
            case Tier.FAST:
                return settings.fast_model
            case Tier.SMART:
                return settings.smart_model

    def to_json(self, settings: Settings) -> dict[str, str]:
        return {"role": self.role.value, "title": self.title, "model": self.model(settings), "purpose": self.purpose}


RULES = "Use only facts present in the incident notes. When a fact is missing, write 'unknown'. Answer in GitHub markdown, no preamble, no closing remarks."

SPECS: tuple[AgentSpec, ...] = (
    AgentSpec(
        Role.TIMELINE,
        "Timeline agent",
        Tier.FAST,
        "Turns messy notes and logs into an ordered timeline with detection, mitigation and resolution marked.",
        f"You are an SRE scribe. Build a chronological incident timeline as a markdown table with columns Time, Event, Source. Mark the rows where the incident was detected, mitigated and resolved. Finish with one line giving time to detect and time to resolve. {RULES}",
    ),
    AgentSpec(
        Role.ROOT_CAUSE,
        "Root cause agent",
        Tier.SMART,
        "Runs a 5 whys analysis and separates the trigger from the root cause and the contributing factors.",
        f"You are a senior SRE doing a blameless root cause analysis. Write sections: Trigger, 5 Whys (numbered), Root cause (one sentence), Contributing factors (list). Blame systems and processes, never people. {RULES}",
    ),
    AgentSpec(
        Role.ACTIONS,
        "Action items agent",
        Tier.FAST,
        "Proposes concrete follow ups, each with a type, a priority and an owner team.",
        f"You are an engineering manager. Propose 3 to 6 follow up action items as a markdown table with columns Action, Type (prevent, detect, mitigate), Priority (P0, P1, P2), Owner team. Each action must be specific and verifiable. {RULES}",
    ),
    AgentSpec(
        Role.EDITOR,
        "Editor agent",
        Tier.SMART,
        "Reads the three reports and writes one blameless postmortem, fixing contradictions between them.",
        f"You are the postmortem editor. You receive the incident notes and three analyst reports. Merge them into one blameless postmortem with these sections in order: Title (as a # heading), Summary, Impact, Timeline, Root cause, Action items, Lessons learned. Keep tables from the reports. When reports contradict each other, trust the incident notes. {RULES}",
    ),
)

BY_ROLE: dict[Role, AgentSpec] = {spec.role: spec for spec in SPECS}


def analyst_prompt(incident: str) -> str:
    return f"Incident notes:\n<incident>\n{incident}\n</incident>"


def editor_prompt(incident: str, reports: dict[Role, str]) -> str:
    sections = "\n\n".join(f"<report agent=\"{role.value}\">\n{text}\n</report>" for role, text in reports.items())
    return f"{analyst_prompt(incident)}\n\nAnalyst reports:\n{sections}"
