import os
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from postmortem import log
from postmortem.api import create_app
from postmortem.config import Settings
from postmortem.llm import ClaudeSubscriptionModel, IsolatedRunner
from postmortem.repo import InMemoryRunRepository
from postmortem.service import PostmortemService

log.setup("postmortem-agents")
settings = Settings.from_env(os.environ)
background = ThreadPoolExecutor(max_workers=4)


def submit(task: Callable[[], None]) -> None:
    background.submit(task)


service = PostmortemService(
    ClaudeSubscriptionModel(IsolatedRunner(settings.timeout_seconds)),
    InMemoryRunRepository(),
    settings,
    lambda: uuid.uuid4().hex[:12],
    submit,
)
app = create_app(service, settings)
