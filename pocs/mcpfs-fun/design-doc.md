# Design Doc

## Architecture Principles

* One job per module: `protocol.py` routes JSON-RPC, `catalog.py` holds the data, `tools.py` holds the tool logic, `main.py` reads stdin and writes stdout, `log.py` is the only logger.
* Standard library only. No MCP SDK, no test library.
* Immutable data: `Resource`, `Skill` and `Tool` are frozen dataclasses. The catalog never changes after start.
* Dependencies go through constructors: `Server(catalog, tools)` takes its data, so tests build a server without stdin or stdout.
* stdout carries JSON-RPC only. Every log line goes to stderr.
* Fail loud: bad tool input returns `isError: true`, and an unknown method, tool or resource returns a JSON-RPC error. mcpfs turns both into a non-zero exit code.
* Only what is built is shown here. Nothing below is planned work.

## Features

| Feature | Where | Why it matters |
|---|---|---|
| 2 notes as files | `resources/notes/fun/*.md` | `cat` reads an MCP resource |
| `haiku` skill with a reference file | `skills/fun/haiku/` | Shows the MCP Skills extension, checked by digest and size |
| `add`, `word_count`, `shout` tools | `tools/` | Tools run as bash scripts with named options, a JSON argument or JSON on stdin |
| Catalog search | `search` | Finds names and descriptions without calling the server |
| URI in xattr | `user.mcp.uri` | The original MCP URI stays on the file |
| Linux FUSE on macOS | `Containerfile` | podman gives a Linux kernel with `/dev/fuse` |

## Overall Diagram

![architecture](printscreens/architecture.png)

1. A shell in the container runs `ls`, `cat` or a tool script under `/mnt/mcp`.
2. The Linux kernel sends FUSE requests to `mcpfs-fusefs`.
3. `mcpfs-fusefs` sends JSON-RPC over stdio to `python3 -m notes_mcp.main`.
4. At mount time mcpfs calls `server/discover` (refused), `initialize`, `resources/list`, `skills/list` and `tools/list`, then builds a read-only tree.
5. Reading a file calls `resources/read`. Running a tool calls `tools/call`.

## TradeOffs

| Choice | Gain | Cost |
|---|---|---|
| Run in podman | Works on macOS | Needs `SYS_ADMIN`, `/dev/fuse`, unconfined seccomp and apparmor. The mount is only visible inside the container |
| Build mcpfs from source | No binary release needed, pinned commit | The first build compiles Rust and takes a few minutes |
| No MCP SDK | Every message is plain to read, no dependency | Only 7 methods are implemented. No HTTP, no subscriptions, no pagination |
| stdio transport | No port, no auth | One client per server process |
| Static catalog in code | Simple, easy to test | Remount to change content. mcpfs reads names only at mount time |
| unittest instead of pytest | One less library | More verbose assertions |

## Decisions

| # | Decision | Reason |
|---|---|---|
| 1 | Python stack for the server | mcpfs is already Rust. The part you write is the MCP server, and mcpfs tests its own server in Python |
| 2 | Pin mcpfs to commit `48b359f` | Builds give the same result each time. Change `MCPFS_COMMIT` in `Containerfile` to move it |
| 3 | Send `"directoryRead": false` in the skills extension | mcpfs at `48b359f` panics with `no entry found for key` at `vfs/src/mcp.rs:700` when the key is missing. A unit test pins this |
| 4 | Refuse `server/discover` with `-32601` | mcpfs then falls back to the `initialize` handshake, which is simpler |
| 5 | Reject `bool` for integer fields | `True` is an `int` in Python, so `add --a true` would work without this check |
| 6 | Tool results in `structuredContent` and as text | mcpfs prints `structuredContent`. Other clients can read the text |
| 7 | Skill URIs under `skill://fun/haiku/` | mcpfs keeps the URI path, so the skill shows up at `skills/fun/haiku/SKILL.md` |

## How to Run

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/cli.sh ls /mnt/mcp
./scripts/cli.sh /mnt/mcp/tools/add --a 2 --b 40
./scripts/status.sh
./scripts/stop-all.sh
```

## How to Test

```bash
./scripts/test-all.sh
```

* `./scripts/unit-test.sh`: 15 unit tests in `server/tests/test_protocol.py` for the handshake, resources, skill digests, tools and the stdio loop, plus `ty check`.
* `./scripts/integration-test.sh`: starts the container and runs 12 checks from `container/check.sh` against the live FUSE mount.

## All REST Endpoints

None. Nothing listens on a port. The server speaks MCP JSON-RPC over stdio:

| Method | Params | Result |
|---|---|---|
| `initialize` | none | `protocolVersion` `2025-11-25`, capabilities `resources`, `tools`, `extensions.io.modelcontextprotocol/skills` |
| `server/discover` | none | error `-32601` |
| `ping` | none | `{}` |
| `resources/list` | none | 2 notes with `uri`, `name`, `description`, `mimeType`, `size` |
| `resources/read` | `uri` | `contents` with the text, or error `-32602` for an unknown URI |
| `skills/list` | none | 1 skill with `frontmatter` and files with `size` and `sha256:` digest |
| `tools/list` | none | 3 tools with `inputSchema` |
| `tools/call` | `name`, `arguments` | `structuredContent` and text, `isError: true` for bad input, error `-32602` for an unknown tool |
| notifications | any | no reply |

| Tool | Input | Output |
|---|---|---|
| `add` | `a`: integer, `b`: integer | `{"sum": a + b}` |
| `word_count` | `text`: string | `{"words": n, "chars": n}` |
| `shout` | `text`: string | `{"text": "TEXT!"}` |
