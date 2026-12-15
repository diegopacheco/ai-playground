from collections.abc import Awaitable, Callable, Iterable

type Message = dict[str, object]
type Scope = dict[str, object]
type Receive = Callable[[], Awaitable[Message]]
type Send = Callable[[Message], Awaitable[None]]
type ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def header(scope: Scope, name: str) -> str | None:
    raw = scope.get("headers")
    if not isinstance(raw, Iterable):
        return None
    wanted = name.lower().encode()
    for key, value in raw:
        if isinstance(key, bytes) and key.lower() == wanted and isinstance(value, bytes):
            return value.decode()
    return None


def text(scope: Scope, key: str) -> str:
    value = scope.get(key)
    return value if isinstance(value, str) else ""
