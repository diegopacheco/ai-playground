# Spring AI ModelGraphAgent: Tagline Studio

A Spring Boot 4 app that runs a Spring AI `ModelGraphAgent`. The agent drafts a product tagline with a model, checks it with plain Java rules, loops back to redraft when it fails, pauses for a human to approve, and resumes from a file checkpoint to publish the result.

The model is the local `claude -p` CLI, called through a Spring AI `ChatModel` adapter. It uses the CLI login. No API key is needed or read.

Based on the Spring blog post [Inside ModelGraphAgent: your agent as a graph](https://spring.io/blog/2026/12/09/spring-ai-modelgraphagent).

## How it works

1. The UI posts a `Brief` (product, audience) to `POST /api/taglines`.
2. `TaglineService` runs the `ModelGraphAgent` built in `TaglineGraph`.
3. The `draft` node calls the model with `ctx.call(..)` and returns a typed `Draft`.
4. The `check` node runs `TaglineRules` (10 words max, no hype words) and stores the `Verdict` in the run storage.
5. A conditional edge sends a failing draft back to `draft` with the problems as feedback, up to 3 attempts.
6. The `approve` node is `AgentNodes.interrupt(..)`. The run stops with `InteractionRequiredException` and the API returns the run id.
7. `CheckpointFeature` with a `FileCheckpointStore` saved the run after each node.
8. `POST /api/taglines/{sessionId}/{runId}/decision` calls `resumeResult(..)`. The run continues at `approve`, the model is not called again, and `publish` returns the `Tagline`.

## Architecture

![Architecture](diagram/architecture.png)

## Features

- Typed graph agent: nodes take and return records (`Brief`, `Draft`, `Verdict`, `Approval`, `Tagline`), so wrong wiring is a compile error.
- Guardrail loop: a conditional edge retries a bad draft with the reasons, and the 3 attempt cap stops a runaway loop.
- Human in the loop: the run pauses at `approve` and waits, with nothing running, until a decision arrives.
- Durable runs: checkpoints go to files in `.run/checkpoints`, so an approval still works after an app restart.
- No API key: the `ChatModel` shells out to `claude -p` with no tools, no MCP servers and an empty working directory.
- Correlation ids: every request gets an `X-Correlation-Id` that is logged and echoed back.

## Stack

- Java 25: records and pattern matching for the domain and error mapping.
- Spring Boot 4.2.0: web server, config properties and the test harness.
- Spring AI 2.1.0 `ChatModel`: the model contract the agent calls.
- Spring AI Agent 0.8.0 (`org.springframework.experimental.ai`): `ModelGraphAgent`, `AgentNodes`, `Graph`, `CheckpointFeature`.
- Claude Code CLI (`claude -p`): the model, through the local login.
- Maven: build, unit tests (surefire) and integration tests (failsafe).
- Plain HTML and JavaScript: one static page, no frontend build.

## Contracts/APIs

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/taglines` | `{"product":"Lumen desk lamp","audience":"developers who code at night"}` | `PendingApproval`: `sessionId`, `runId`, `tagline`, `attempts`, `problems` |
| POST | `/api/taglines/{sessionId}/{runId}/decision` | `{"approved":true,"comment":"ship it"}` | `Tagline`: `product`, `text`, `attempts`, `problems`, `approved`, `comment` |

Errors are `ProblemDetail` JSON: 400 for a blank product or audience, 502 when the `claude` CLI fails, 500 for anything else.

## Key data structures and design decisions

- The graph is built with `Graph.builder()` because it has a cycle. Edges out of `check` are tested in order: first the retry edge (`Verdict::shouldRetry`, transformed with `Verdict::retry`), then the plain edge to `approve`.
- Data flows on edges. Only the `Verdict` goes into run storage (`SerializableStorage.Key`), because `publish` needs it after `approve`, which only outputs the `Approval`.
- When 3 drafts fail, the run still goes to the human with the problems listed. The human decides, not the loop.
- `AgentSdkChatModel` turns the prompt into one `claude -p` call: the agent instructions become `--system-prompt`, the conversation becomes a labelled transcript, so a retry shows the model its last answer.
- `ClaudeCodeAgent` builds the argument list and `ProcessCommandRunner` runs it with no shell, a 60 second limit and a temp working directory, so no project `CLAUDE.md` is loaded.
- Edge conditions are pure functions of the node output, so a resumed run takes the same path.

## How to run the app/tests

Needs Java 25, Maven and a logged in `claude` CLI.

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/ui.sh
./scripts/test-all.sh
./scripts/stop-all.sh
```

Test output:

```
Tests run: 3  ProcessCommandRunnerTest
Tests run: 5  TaglineRulesTest
Tests run: 5  TaglineGraphTest
Tests run: 3  AgentSdkChatModelTest
Tests run: 16, Failures: 0, Errors: 0, Skipped: 0
Tests run: 3  TaglineApiIT
Tests run: 3, Failures: 0, Errors: 0, Skipped: 0
PASS claude -p drafted a tagline and the run paused for approval
PASS approval resumed the run from its file checkpoint
```

Unit and integration tests use a scripted model and a fake CLI, so they run offline. The e2e test calls the real `claude -p`.

## Printscreens

The brief form. The pills at the top show the graph nodes.

![Brief](printscreens/1-brief.png)

The model drafted a tagline that passed the guardrail on the first attempt. The run is paused at the `approve` node and waits for the human.

![Waiting for approval](printscreens/2-waiting-approval.png)

After Approve, the run resumed from its checkpoint and the `publish` node returned the final tagline.

![Approved](printscreens/3-approved.png)

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Checks java, mvn and claude, downloads dependencies |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Builds the Spring Boot jar |
| `./scripts/start-all.sh` | Starts the app and prints the full link |
| `./scripts/status.sh` | Shows the app port as UP or DOWN |
| `./scripts/test-all.sh` | Runs unit, integration and, when the app is up, e2e tests |
| `./scripts/unit-test.sh` | Runs the unit tests |
| `./scripts/integration-test.sh` | Runs the integration tests |
| `./scripts/e2e-test.sh` | Drafts and approves a tagline against the running app with the real model |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops the app |

Ports are declared in `scripts/ports.env`.

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/status.sh
./scripts/ui.sh
./scripts/stop-all.sh
```
