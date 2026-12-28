<p align="center"><img src="docs/logo.svg" alt="snip logo" width="120" /></p>

# snip

A CLI that saves shell commands under a name and fills in the changing parts later. It is a POC of [Crust](https://crustjs.com/), a TypeScript framework for CLIs used by people and by AI agents.

You save `kubectl rollout restart deploy/{{app}} -n {{ns}}` once. Later you ask for it with `app=api` and `ns=prod`. An agent can ask for it too, through MCP, with no extra code.

## How it works

1. Each command is one file in `src/commands/`. It declares its arguments, flags, result shape and action.
2. `src/app.ts` adds the commands and the Crust extensions to one root command.
3. Crust parses the input and checks it against the declared types and Zod schemas. Bad input exits with 2 and the action never runs.
4. The action gets the snippet library from a Crust Context, which is created only when a command reads it.
5. The action returns data. In a terminal, `.print()` turns it into text. With `--json` the same data is printed as JSON. Over MCP it is the tool result.
6. `snip` never runs a saved command. It only prints it.

## Architecture

![Architecture of snip](docs/architecture.png)

## Features

| Feature | Why |
|---|---|
| `add`, `list`, `fill`, `rm` | Save, find, use and delete snippets |
| `{{placeholders}}` | One snippet serves every app and environment. A missing or misspelled value is refused |
| `--json` on every command | Scripts read data, not a table. Errors carry a `code` |
| `snip mcp` | Agents get `add`, `list` and `fill` as tools with input and output schemas |
| `rm` asks first | It needs a yes or `--yes`, and it is not an MCP tool |
| Typo hints and next steps | `snip lsit` suggests `list`, and a missing snippet points to `snip list` |
| Shell completion | `snip completion zsh` prints the script. Bash, fish and PowerShell work too |
| Standalone binary | `crust build` makes one file that needs no Bun or Node.js on the target machine |

## Stack

| Tool | Why |
|---|---|
| TypeScript 7 | Crust infers the type of every argument and flag |
| Bun | Installs, runs the tests and compiles the binary |
| crustjs 0.15 | Commands, contexts and extensions |
| @crustjs/mcp | Serves the commands as MCP tools |
| @crustjs/store | Typed JSON file with a lock between processes |
| @crustjs/format | The table printed by `list` |
| Zod 4 | One schema for the stored file, the arguments and the MCP output |

The ts stack also has Vite, React and TanStack. They are not here because this project has no UI.

## Commands

| Command | Input | Result with `--json` |
|---|---|---|
| `snip add <name> <command>` | `-d` description, `-t` tag (repeat) | `{name, command, description, tags}` |
| `snip list` | `-t` tag, `-m` text | a list of snippets |
| `snip fill <name>` | `-s name=value` (repeat) | `{name, command}` |
| `snip rm <name>` | `-y` to skip the question | `{removed}` |
| `snip mcp` | JSON-RPC on stdin | JSON-RPC on stdout |
| `snip mcp config` | `--client claude`, `cursor` or `vscode` | the client settings to paste |

| Exit code | Meaning |
|---|---|
| 0 | Done |
| 1 | The command failed. Codes: `SNIPPET_NOT_FOUND`, `DUPLICATE_SNIPPET`, `PLACEHOLDER_MISMATCH`, `CONFIRMATION_REQUIRED` |
| 2 | Wrong usage, such as an unknown flag or a bad name |

## Data and design decisions

```ts
type Snippet = { name: string; command: string; description: string; tags: string[] };
```

* Snippets live in `snip/snippets.json` inside the user data folder. `XDG_DATA_HOME` changes the folder.
* `src/domain/` does not import Crust. It knows storage only through the `SnippetStorage` interface, so unit tests use memory.
* Every change reads and writes the file under a lock, so two terminals saving at once lose nothing.
* A damaged file is an error. It is never replaced with an empty one.
* Values are inserted as typed, with no shell quoting. Read the printed command before you run it.

## Run it

It needs Bun 1.4 or newer and Node.js 24 or newer.

```bash
./scripts/setup.sh
./scripts/run.sh
```

`run.sh` walks through every feature with temporary data. To use it yourself:

```bash
./scripts/cli.sh add restart 'kubectl rollout restart deploy/{{app}} -n {{ns}}' -t k8s -d 'Restart a deployment'
./scripts/cli.sh list
./scripts/cli.sh fill restart --set app=api --set ns=prod
```

```text
Saved restart
Next steps:
  Print it ready to run:
    snip fill restart --set app=VALUE --set ns=VALUE

NAME     COMMAND                                           TAGS  DESCRIPTION
restart  kubectl rollout restart deploy/{{app}} -n {{ns}}  k8s   Restart a deployment

kubectl rollout restart deploy/api -n prod
```

To give it to an agent, print the settings and paste them into the client:

```bash
./scripts/cli.sh mcp config
```

## Tests

| Kind | Tests | What it covers |
|---|---|---|
| Unit | 13 | Filling, filters and library rules, with storage in memory |
| Integration | 11 | The whole CLI in process with real files, and the `rm` question on a fake terminal |
| End to end | 4 | The built binary: data kept between runs, 8 saves at once, and MCP calls |

There are no printscreens because there is no UI.

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs dependencies |
| `./scripts/run.sh` | Shows every feature in action, including an MCP call, with temporary data |
| `./scripts/build-all.sh` | Builds the binary for this machine into `.crust/` |
| `./scripts/cli.sh` | Builds when the source changed, then runs snip with your arguments |
| `./scripts/test-all.sh` | Type check, then every test kind |
| `./scripts/unit-test.sh` | Runs the unit tests |
| `./scripts/integration-test.sh` | Runs the integration tests |
| `./scripts/e2e-test.sh` | Runs the end to end tests on the binary |

There are no start, stop, status or ui scripts because nothing here listens on a port.
