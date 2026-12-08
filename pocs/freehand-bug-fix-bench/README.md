<p align="center"><img src="assets/logo.svg" width="720" alt="Freehand Bug Fix Bench"></p>

# Freehand Bug Fix Bench

A POC of [Microsoft Freehand](https://github.com/microsoft/FreeHand), the agent harness from Microsoft Research that gives a frontier model one `bash` tool and lets it decide everything else. The bench hands Freehand a small broken project, checks the fix with the original tests, and asks Claude to review the diff. Freehand runs on a ChatGPT plan sign-in and Claude runs on a Claude subscription through the `claude` CLI, so no API key is used.

## How it Works?

1. You pick one of 3 broken projects in the UI and press Run.
2. The bench copies it to a temp folder and commits it as a git baseline.
3. It runs the tests and they must fail, or the project proves nothing.
4. It runs `freehand -p "<task>" --json` in that folder. The task is one sentence: fix the bug, do not edit the tests.
5. Every JSON line Freehand prints (bash commands, outputs, reply text, token meter) streams to the page over Server-Sent Events.
6. The bench puts back the original test files and runs them itself, so an agent that edits tests gets no credit.
7. `git diff` shows what Freehand changed.
8. The diff goes to Claude through `ClaudeCodeAgent` from the Python agents-sdk, isolated: no tools, no MCP, empty folder.
9. The page shows fixed or not fixed, and Claude's APPROVE or REJECT.

## Architecture

![Architecture](assets/architecture.png)

## Features

- Live feed of the harness: each bash command Freehand chooses shows up as it runs, so you see the "one tool" idea at work.
- Ground truth from the original tests: the bench restores the test files before it verifies, so editing tests cannot fake a pass.
- Second opinion from another vendor: GPT fixes, Claude reviews, and the review sees whether the tests passed.
- Token and cost meter from Freehand's own `result` event.
- Privacy: workspace paths and the OS user name are masked before any event reaches the browser.
- Subscriptions only: ChatGPT plan for Freehand, Claude subscription for the reviewer, no API keys.
- "How it works" tab that explains Freehand and every step of the bench.

## Stack

- Python 3.15: Freehand and the agents-sdk are Python, so no bridge is needed.
- uv: one tool for the venv, the dependencies and running everything.
- Granian: ASGI server; the app is a plain ASGI callable with no web framework.
- Freehand 0.1.3 (`freehand-ai`): the harness under test, installed as a uv tool.
- agents-sdks Python package: `ClaudeCodeAgent` runs `claude -p` for the review.
- pytest and ty: tests and type checking.
- Plain HTML, CSS and JavaScript: one `web/index.html` with `EventSource`, no frontend build.

## Contracts/APIs

| Method | Path | Body | Answer |
|---|---|---|---|
| GET | `/` | | the UI |
| GET | `/api/health` | | `{"status": "up"}` |
| GET | `/api/fixtures` | | `[{"id", "title", "description", "bug", "task"}]` |
| POST | `/api/runs` | `{"fixture": "lru-cache"}` | `201 {"id", "fixture"}`, 404 for an unknown fixture, 400 without one |
| GET | `/api/runs/{id}/events` | | `text/event-stream`, one `{"step", "kind", "message"}` per event, ends after `kind=finished` |

`step` is one of `workspace`, `baseline`, `harness`, `verify`, `diff`, `review`. `kind` is one of `step_start`, `step_end`, `info`, `command`, `output`, `text`, `meter`, `error`, `finished`. Every response carries `x-correlation-id`.

Settings come from the environment: `BENCH_PORT` (8790), `FREEHAND_MODEL` (empty uses Freehand's default for the plan), `FREEHAND_TIMEOUT_S` (900), `REVIEWER_MODEL` (`claude-opus-5-5`), `BENCH_WORKSPACES_DIR` (system temp folder).

## Key data structures and design decisions

- `BenchEvent(step, kind, message)` is the only thing the UI receives. `harness.translate` maps each Freehand JSON event to one, and unknown event types are dropped, as Freehand's schema 1 asks.
- `Harness` and `Reviewer` are Protocols. `FreehandHarness` and `ClaudeReviewer` are the real ones; tests inject fakes, so the pipeline is tested without any model.
- `BenchService` runs the 6 steps in a background thread and appends events to `RunStore`; the SSE handler reads them by index. No queue, no broker.
- A Freehand `result` with `status=error` (for example, not signed in) stops the run. It does not go on to review an empty diff.
- Each workspace gets a `.gitignore` for `__pycache__/`, so the diff Claude reviews holds source changes only. Claude itself flagged the `.pyc` files in an early run.
- The fixtures use only the standard library `unittest`, so Freehand needs nothing installed to run them.

## Fixtures

| Fixture | Bug |
|---|---|
| `bill-splitter` | rounding each share down loses cents, the shares do not sum to the bill |
| `hotel-nights` | checkout day counted as a night, back-to-back bookings seen as a collision |
| `lru-cache` | `get()` does not refresh recency, so a key just read is evicted first |

Live result on 2026-12-08: Freehand fixed 3 of 3 with 3 to 4 bash commands each, between 0.013 and 0.019 USD on its meter, and Claude approved all 3.

## How to run the app/tests

Prerequisites: `uv`, `git`, the `claude` CLI signed in, and the agents-sdks repository checked out next to this repository's parent folder (see `[tool.uv.sources]` in `pyproject.toml`).

```bash
./scripts/setup.sh
freehand login
./scripts/build-all.sh
./scripts/test-all.sh
./scripts/start-all.sh
./scripts/ui.sh
./scripts/stop-all.sh
```

`freehand login` opens a ChatGPT sign-in page in the browser, needed once.

## Printscreens

Start: the 3 broken projects on the left, the 6 steps on top, all waiting.

![Start](printscreens/01-bench-start.png)

Running: Freehand is in its first turns. The feed shows the bash commands it chose, such as `ls -la`, and their output. The tests before the fix already failed.

![Running](printscreens/02-bench-running.png)

Finished: all 6 steps are green. The original tests pass, the diff is 2 one-token changes in `booking.py`, Claude approves, and the meter shows tokens and cost.

![Finished](printscreens/03-bench-finished.png)

How it works: what Freehand is, how it differs from a typical harness, and what each bench step does.

![How it works](printscreens/04-how-it-works.png)

## Skills used to build this POC

- `stacks-skill`: the Python stack (Python 3.15, uv, ty, Granian, Protocols, frozen dataclasses, one logger, one config, one error hierarchy).
- `scripts-skill`: the `scripts/` folder and the Scripts section below.
- `readme-skill`: this README, the hand-drawn diagram and the printscreens.
- `git-gh-skill`: the commit format, local commit only, no push.
- `prose-llm-talk`: how progress and summaries were reported while building it.

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs dependencies and Freehand, warns when Freehand is not signed in |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Syncs dependencies, type checks with ty, imports the app |
| `./scripts/start-all.sh` | Starts the bench and prints its link |
| `./scripts/status.sh` | Shows the bench port as UP or DOWN |
| `./scripts/test-all.sh` | Runs every test suite |
| `./scripts/unit-test.sh` | Runs the pytest suite |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops the bench |

Ports are declared in `scripts/ports.env`.

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/status.sh
./scripts/ui.sh
./scripts/stop-all.sh
```
