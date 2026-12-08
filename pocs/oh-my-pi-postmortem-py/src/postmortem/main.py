import os
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from postmortem import log
from postmortem.api import create_app
from postmortem.config import Engine, Settings
from postmortem.llm import ClaudeSubscriptionModel, IsolatedRunner, LanguageModel
from postmortem.omp import OmpRpcModel
from postmortem.repo import InMemoryRunRepository
from postmortem.service import PostmortemService

log.setup("oh-my-pi-postmortem")
logger = log.get(__name__)
settings = Settings.from_env(os.environ)
background = ThreadPoolExecutor(max_workers=4)


def language_model(settings: Settings) -> LanguageModel:
    match settings.engine:
        case Engine.OMP:
            return OmpRpcModel(settings.omp_binary, settings.timeout_seconds)
        case Engine.CLAUDE:
            return ClaudeSubscriptionModel(IsolatedRunner(settings.timeout_seconds))


def submit(task: Callable[[], None]) -> None:
    background.submit(task)


logger.info("engine=%s fast=%s smart=%s", settings.engine.value, settings.fast_model, settings.smart_model)
service = PostmortemService(
    language_model(settings),
    InMemoryRunRepository(),
    settings,
    lambda: uuid.uuid4().hex[:12],
    submit,
)
app = create_app(service, settings)
