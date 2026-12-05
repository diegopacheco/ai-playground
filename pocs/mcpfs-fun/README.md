# mcpfs-fun

<img src="printscreens/architecture.png" width="520" alt="architecture"/>

A small working setup for [openai/mcpfs](https://github.com/openai/mcpfs). A Python MCP server with no libraries gets mounted as a Linux filesystem. Its notes become files you `cat`, its skill becomes a `SKILL.md`, and its tools become bash scripts you run.

mcpfs needs Linux FUSE, so everything runs in a podman container. That way it also works on macOS.

## How it Works

1. The `Containerfile` clones openai/mcpfs at a pinned commit and builds `mcpfs-fusefs` with Cargo.
2. The runtime image is `python:3.15-slim-trixie` with `fuse3`, the mcpfs binary and the `notes_mcp` package.
3. `container/mount.sh` runs `mcpfs-fusefs mount stdio:// /mnt/mcp -- python3 -m notes_mcp.main`.
4. mcpfs starts the Python server, sends `initialize`, then lists resources, skills and tools over JSON-RPC on stdio.
5. It builds a read-only tree under `/mnt/mcp`: `resources/`, `skills/`, `tools/` and a `search` script.
6. Running `/mnt/mcp/tools/add --a 2 --b 40` turns the options into JSON, mcpfs sends `tools/call`, and the result prints to stdout.

## Architecture

The diagram above shows the four layers. Everything runs inside one podman container with `/dev/fuse` and `SYS_ADMIN`.

| Part | Path | Job |
|---|---|---|
| MCP server | `server/src/notes_mcp/` | Speaks MCP JSON-RPC over stdio |
| Catalog | `server/src/notes_mcp/catalog.py` | 2 notes and the `haiku` skill, with sizes and SHA-256 digests |
| Tools | `server/src/notes_mcp/tools.py` | `add`, `word_count`, `shout` with input checks |
| Protocol | `server/src/notes_mcp/protocol.py` | Routes methods, maps errors to JSON-RPC errors or `isError` results |
| Stdio loop | `server/src/notes_mcp/main.py` | One JSON line in, one JSON line out |
| Logging | `server/src/notes_mcp/log.py` | Logs to stderr, so stdout stays clean for JSON-RPC |
| Image | `Containerfile` | Builds mcpfs from source, then the runtime image |
| Mount | `container/mount.sh` | Starts the FUSE mount at `/mnt/mcp` |
| Checks | `container/check.sh` | 12 checks against the live mount |

## Features

* Resources as files: `cat /mnt/mcp/resources/notes/fun/hello.md` reads an MCP resource.
* Skills as folders: `/mnt/mcp/skills/fun/haiku/SKILL.md` and its `references/` file, checked against the digest the server sends.
* Tools as scripts: named options, a JSON argument or JSON on stdin all work. `--help` prints the schema.
* Search: `/mnt/mcp/search count` finds `tools/word_count` without calling the server.
* Bad input exits non-zero, so tools work in shell pipelines and `set -e` scripts.
* The original MCP URI is kept as an xattr: `getfattr -n user.mcp.uri`.

## Stack

* Python 3.15: the MCP server, standard library only.
* uv: runs the tests and the type checker.
* ty: type checks the server and the tests.
* unittest: standard library tests, no extra library.
* Rust 1.100 and Cargo: build openai/mcpfs from source in the container.
* podman: gives a Linux kernel with FUSE on macOS.

## Contracts

The server speaks MCP over stdio. These are the methods it answers:

| Method | Result |
|---|---|
| `initialize` | protocol `2025-11-25`, capabilities `resources`, `tools` and the skills extension |
| `server/discover` | error `-32601`, so mcpfs falls back to `initialize` |
| `resources/list`, `resources/read` | 2 notes and the 2 skill files |
| `skills/list` | 1 skill manifest with file size and `sha256:` digest |
| `tools/list`, `tools/call` | 3 tools, result in `structuredContent` |
| notifications | no reply |

Mounted tree:

```text
/mnt/mcp/search
/mnt/mcp/resources/notes/fun/hello.md
/mnt/mcp/resources/notes/fun/mcpfs.md
/mnt/mcp/resources/skill/fun/haiku/SKILL.md
/mnt/mcp/skills/fun/haiku/SKILL.md
/mnt/mcp/skills/fun/haiku/references/syllables.md
/mnt/mcp/tools/add
/mnt/mcp/tools/shout
/mnt/mcp/tools/word_count
```

## Design Decisions

* No MCP SDK. The protocol needed here is 7 methods, and a plain JSON-RPC loop shows what mcpfs sends.
* Frozen dataclasses for `Resource`, `Skill` and `Tool`. The catalog never changes after start.
* Tool input errors return `isError: true`, and unknown tools or resources return a JSON-RPC error. mcpfs turns both into a non-zero exit.
* `bool` is rejected for integer fields because `True` is an `int` in Python.
* The skills extension sends `"directoryRead": false` on purpose. mcpfs at commit `48b359f` panics with `no entry found for key` at `vfs/src/mcp.rs:700` when the key is missing. A unit test pins this.
* mcpfs is pinned to commit `48b359f` in the `Containerfile` so builds repeat. Change `MCPFS_COMMIT` to move it.

## Session

```text
$ ./scripts/cli.sh ls /mnt/mcp
resources
search
skills
tools

$ ./scripts/cli.sh cat /mnt/mcp/resources/notes/fun/mcpfs.md
# mcpfs

mcpfs turns MCP resources, skills and tools into files.
Tools become bash scripts you can run.

$ ./scripts/cli.sh /mnt/mcp/tools/add --a 2 --b 40
{"sum":42}

$ ./scripts/cli.sh /mnt/mcp/search count
tools/word_count
```

## How to run

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/cli.sh /mnt/mcp/tools/word_count --text "files are tools"
./scripts/show-usage.sh
./scripts/stop-all.sh
```

## How to test

```bash
./scripts/test-all.sh
```

* `./scripts/unit-test.sh`: 15 unit tests for the protocol, the digests and the tools, plus `ty check`.
* `./scripts/integration-test.sh`: starts the container and runs the 12 checks in `container/check.sh` against the live FUSE mount.

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs the Python dev dependencies with uv and checks podman |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Builds the container image with mcpfs and the server |
| `./scripts/cli.sh` | Runs a command inside the container, next to the mount |
| `./scripts/show-usage.sh` | Walks through 9 steps that show resources, skills, tools, search and pipelines working on the live mount |
| `./scripts/start-all.sh` | Starts the container and waits until `/mnt/mcp` is mounted |
| `./scripts/status.sh` | Shows the mount as UP or DOWN |
| `./scripts/test-all.sh` | Runs every test suite |
| `./scripts/unit-test.sh` | Runs the unit tests and ty |
| `./scripts/integration-test.sh` | Runs the checks against the live mount |
| `./scripts/stop-all.sh` | Stops and removes the container |

There is no `ports.env`, because nothing listens on a port. The mount lives inside the container, at `/mnt/mcp`.
