import uuid
from typing import Protocol


class Ids(Protocol):
    def next(self) -> str: ...


class UuidIds:
    def next(self) -> str:
        return uuid.uuid4().hex[:12]
