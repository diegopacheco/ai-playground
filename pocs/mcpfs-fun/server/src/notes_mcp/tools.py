from collections.abc import Callable, Mapping
from dataclasses import dataclass

type Json = dict[str, object]


class ToolInputError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    properties: Json
    required: tuple[str, ...]
    run: Callable[[Mapping[str, object]], Json]

    def listing(self) -> Json:
        schema: Json = {"type": "object", "properties": self.properties, "required": list(self.required)}
        return {"name": self.name, "description": self.description, "inputSchema": schema}


def _int(args: Mapping[str, object], name: str) -> int:
    value = args.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolInputError(f"{name} must be an integer")
    return value


def _str(args: Mapping[str, object], name: str) -> str:
    value = args.get(name)
    if not isinstance(value, str):
        raise ToolInputError(f"{name} must be a string")
    return value


def add(args: Mapping[str, object]) -> Json:
    return {"sum": _int(args, "a") + _int(args, "b")}


def word_count(args: Mapping[str, object]) -> Json:
    text = _str(args, "text")
    return {"words": len(text.split()), "chars": len(text)}


def shout(args: Mapping[str, object]) -> Json:
    return {"text": f"{_str(args, 'text').upper()}!"}


def default_tools() -> tuple[Tool, ...]:
    number = {"type": "integer"}
    text = {"type": "string", "description": "Any text."}
    return (
        Tool("add", "Add two integers", {"a": number, "b": number}, ("a", "b"), add),
        Tool("word_count", "Count the words and characters of a text", {"text": text}, ("text",), word_count),
        Tool("shout", "Return the text in upper case with an exclamation mark", {"text": text}, ("text",), shout),
    )
