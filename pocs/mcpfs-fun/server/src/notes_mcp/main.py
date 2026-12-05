import json
import sys
from typing import TextIO

from notes_mcp import log
from notes_mcp.catalog import default_catalog
from notes_mcp.protocol import Server
from notes_mcp.tools import default_tools


def serve(server: Server, lines: TextIO, out: TextIO) -> None:
    for line in lines:
        if not line.strip():
            continue
        reply = server.handle(json.loads(line))
        if reply is not None:
            out.write(json.dumps(reply) + "\n")
            out.flush()


def main() -> None:
    log.setup("notes-mcp")
    serve(Server(default_catalog(), default_tools()), sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
