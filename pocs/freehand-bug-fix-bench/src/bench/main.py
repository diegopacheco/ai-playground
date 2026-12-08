import os

from bench import log
from bench.api import App
from bench.config import Settings
from bench.fixtures import FixtureCatalog
from bench.harness import FreehandHarness
from bench.reviewer import ClaudeReviewer
from bench.runs import RunStore
from bench.service import BenchService


def create_app(settings: Settings) -> App:
    log.setup()
    store = RunStore()
    service = BenchService(
        catalog=FixtureCatalog(settings.fixtures_dir),
        store=store,
        harness=FreehandHarness(settings.freehand_bin, settings.freehand_model, settings.freehand_timeout_s),
        reviewer=ClaudeReviewer(settings.reviewer_model),
        workspaces=settings.workspaces_dir,
    )
    return App(service, store, settings.web_dir)


app = create_app(Settings.from_env(os.environ))
