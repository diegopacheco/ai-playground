import os
from datetime import UTC, datetime

from ontology_gate import api, log, scenarios, vocabulary
from ontology_gate.config import Settings
from ontology_gate.service import ShopService


def create_service(settings: Settings) -> ShopService:
    return ShopService(
        vocabulary.load(settings.ontology_dir),
        scenarios.load(settings.ontology_dir / "scenarios.json"),
        lambda: datetime.now(UTC),
    )


def create_app() -> api.App:
    log.setup()
    return api.create(create_service(Settings.from_env(os.environ)))
