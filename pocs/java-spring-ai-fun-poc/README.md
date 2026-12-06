# java-spring-ai-fun-poc

A Spring Boot 4.2 app that runs 3 agents built with [Spring AI Agent 0.8.0](https://github.com/spring-projects-experimental/spring-ai-agent) on Spring AI 2.1.0. No AI provider SDK and no API key: the model is a Spring AI `ChatModel` that runs the Claude Code CLI (`claude -p`) as a child process.

Announcement blog post: https://spring.io/blog/2026/12/03/spring-ai-agent-announcement

## How it works

1. `ClaudeCliChatModel` implements Spring AI `ChatModel`. Every `call(Prompt)` becomes one `claude -p` run.
2. The system message goes to `--system-prompt`. The other messages go to stdin as plain text (a single turn as is, many turns as a `User:` / `Assistant:` transcript).
3. `claude` runs with `--tools ""`, an empty `--mcp-config`, `--strict-mcp-config`, `--setting-sources project` and `--no-session-persistence`, from an empty temp directory. It behaves as a plain model: no tools, no MCP servers, no user instructions, nothing saved.
4. `stream(Prompt)` returns one chunk with the full answer, because `ChatClientAgent` and `ModelGraphAgent` call `stream()`.
5. `ProcessCliRunner` writes stdin, reads stdout and stderr on virtual threads, kills the process after the timeout, and throws `ClaudeCliException` on a non zero exit.
6. The 3 agents only see a `ChatModel`. They do not know a CLI is behind it.

## Architecture

![architecture](diagram/architecture.png)

## Features

* Chat with a `ChatClientAgent<String, String>`: the smallest agent, one `ChatClient` exposed as an `Agent`.
* Rebooking with a `GraphAgent<String, Rebooking>`: shows a model step and plain Java steps in one typed graph.
  * `triage` is a subagent: a `ChatClientAgent<String, Disruption>` that turns the passenger message into a record with structured output.
  * `rebook` is `AgentNodes.parallel` over 3 searches (flights, partners, rail) with `SelectionPolicy.all()`. The earliest arrival before the deadline wins.
* Haiku approval with a `ModelGraphAgent<String, Review>`: shows human in the loop.
  * The model drafts with `AgentNodes.callModel`, then `AgentNodes.interrupt` pauses the run.
  * `CheckpointFeature` with an `InMemoryCheckpointStore` resumes the run with `resumeResult`, without asking the model again.
* One centralized `AppLogger` and a `X-Correlation-Id` filter: every CLI call logs its model and duration.
* One `@RestControllerAdvice`: a blank input is 400, no rebooking option is 404, a CLI failure is 502.

## Stack

* Java 25: records, sealed switch, virtual threads.
* Spring Boot 4.2.0 (Spring MVC): REST API and the static page, on virtual threads.
* Spring AI 2.1.0: `ChatModel`, `ChatClient`, structured output.
* Spring AI Agent 0.8.0 (`spring-ai-agent`, `spring-ai-agent-checkpoint`): `Agent<I, O>`, graphs, parallel nodes, interrupts, checkpoints.
* Claude Code CLI (`claude -p`): the model, through the user's own Claude Code login.
* JUnit 5, AssertJ and `spring-ai-agent-test` (`ScriptedChatModel`): offline tests.
* Plain HTML and JavaScript: one static page, no frontend build.

## Contracts / APIs

| Method | Path | Body | Answer |
|---|---|---|---|
| POST | `/api/chat` | `{"message":"..."}` | `{"answer":"..."}` |
| POST | `/api/rebook` | `{"message":"AF1234 to Montreal is cancelled, I must land before midnight"}` | `{"disruption":{...},"best":{...},"alternatives":[...]}` |
| POST | `/api/haiku` | `{"topic":"spring"}` | `{"sessionId":"...","runId":"...","haiku":"..."}` |
| POST | `/api/haiku/{sessionId}/{runId}/review` | `{"approved":true,"comment":"..."}` | `{"approved":true,"comment":"..."}` |

Errors are `ProblemDetail` JSON: 400 for blank input, 404 when no option reaches the city in time, 502 when `claude` fails or times out.

## Key data structures and design decisions

* `Disruption(flight, destination, arriveBy)`, `Option(mode, carrier, route, destination, arrival)`, `Rebooking(disruption, best, alternatives)`, `Review(approved, comment)`, `AwaitingApproval(sessionId, runId, haiku)` are records. Agents are typed with them, so a wrong edge in a graph fails at compile time.
* `CliRunner` is the interface at the process boundary. Tests swap in a lambda, so no test needs `claude` installed.
* The searches in the rebooking graph are plain Java nodes over an in-memory `TravelCatalog`, not model tool calls. `claude -p` returns text only, so Spring AI tool calling (and `ToolCallLoop`) is not supported by this `ChatModel`.
* `SearchResult` carries the `Disruption` into each parallel branch, so the combiner can build the `Rebooking` without shared state.
* Checkpoints are in memory: a haiku run can be resumed until the app restarts.

## How to run

You need Java 25, Maven and the Claude Code CLI logged in (`claude` on the `PATH`).

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/ui.sh
./scripts/e2e-test.sh
./scripts/stop-all.sh
```

Change the model with `claude.cli.model` in `src/main/resources/application.properties` (default `haiku`).

## Tests

| Kind | Where | What it proves |
|---|---|---|
| Unit (18) | `src/test/java/**/*Test.java` | CLI flags and stdin, stream gives one chunk, stderr kept out of the answer, timeout kills the process, triage plus parallel picks the earliest arrival, interrupt then resume calls the model once |
| Integration (6) | `src/test/java/**/web/AgentApiIT.java` | The HTTP API with a fake `CliRunner`: 200, 400, 404, 502, correlation id, haiku resume over HTTP |
| End to end (4) | `scripts/e2e-test.sh` | The running app against the real `claude -p` |

## Printscreens

### Chat

The `ChatClientAgent` answers through `claude -p`.

![chat](printscreens/01-chat.png)

### Rebook

`claude -p` turned the message into a `Disruption` (AF1234, Montreal, 23:59). The 3 searches ran in parallel. Air Canada lands first, at 21:15. Air France and Via Rail also land before midnight and show as alternatives.

![rebook](printscreens/02-rebook.png)

### Haiku waiting for approval

The model drafted the haiku, then the interrupt node paused the run. The page shows the run id it will resume.

![haiku waiting](printscreens/03-haiku-waiting.png)

### Haiku approved

The approval resumed the same run from its checkpoint, and the run finished with the typed `Review`.

![haiku approved](printscreens/04-haiku-approved.png)

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Checks java, mvn and claude, downloads dependencies |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Builds the Spring Boot jar |
| `./scripts/start-all.sh` | Starts the app and prints the full link |
| `./scripts/status.sh` | Shows the app port as UP or DOWN |
| `./scripts/test-all.sh` | Runs unit and integration tests, and e2e when the app is up |
| `./scripts/unit-test.sh` | Runs the unit tests |
| `./scripts/integration-test.sh` | Runs the integration tests |
| `./scripts/e2e-test.sh` | Runs the e2e checks against the running app and the real `claude -p` |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops the app |

Ports are declared in `scripts/ports.env` (app on 8080).

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/status.sh
./scripts/ui.sh
./scripts/stop-all.sh
```
