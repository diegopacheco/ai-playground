<p align="center"><img src="assets/logo.png" width="620" alt="Postmortem Agents"></p>

# Postmortem Agents

Paste raw incident notes, chat lines, alerts and log lines. Four Claude agents turn them into one blameless postmortem with a summary, impact, timeline, 5 whys root cause, action items and lessons learned. Every agent call runs through the local `claude -p` CLI on your Claude subscription. No API key is read or needed.

## How it Works?

1. The UI sends the notes to `POST /api/runs`. The server validates them (40 to 20000 chars) and returns a run id at once.
2. A background thread starts three analyst agents in parallel: timeline (haiku), root cause (sonnet) and action items (haiku).
3. Each agent is a `ClaudeCodeAgent` from the agents-sdk Python package. Its runner is swapped for `IsolatedRunner`, which runs `claude -p` in an empty temp folder with tools, MCP servers and user settings off, so the CLI acts as a plain model.
4. `IsolatedRunner` removes `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` from the child env, so the CLI uses your logged in subscription.
5. When all three reports are in, the editor agent (sonnet) reads the notes plus the three reports and writes the final postmortem. The notes win when a report disagrees with them.
6. If any analyst fails, the editor is skipped and the run is marked failed.
7. The UI polls `GET /api/runs/{id}` every second and shows each agent's state, model, time and raw output, then renders the postmortem.

## Architecture

<p align="center"><img src="assets/architecture.png" width="900" alt="Architecture"></p>

## Features

- Parallel analysts: the three reports cost the time of the slowest one, not the sum. A real run took about 7s for all three.
- Model per job: haiku for extraction work, sonnet for reasoning and the final write up, set in one place.
- Subscription only: API key variables are stripped from the CLI process, so nothing is billed to an API account.
- Isolated CLI: empty cwd, no tools, no MCP, no session files, so your own CLAUDE.md and plugins do not change the answers.
- Fail loud: a failed analyst stops the editor, and a crash in the background thread marks the run failed instead of leaving it running.
- How it works tab: the UI explains the flow and reads the live model of each agent from `/api/agents`.
- Correlation id: every response carries `x-correlation-id` and every log line prints it.

## Stack

- Python 3.15: the language from the python stack.
- uv: installs, locks and runs everything.
- Granian: serves the plain ASGI app, no web framework needed.
- agents-sdk (Python): the `ClaudeCodeAgent` that builds the `claude -p` command, pulled in as a local path dependency in `pyproject.toml`.
- Claude Code CLI: the model runtime, logged in with your subscription.
- ty: static type check, part of the build.
- pytest: unit and API tests.
- Vanilla HTML, CSS and JS: one file UI with a small markdown renderer, no frontend build.

## Contracts/APIs

| Method | Path | Body | Answer |
|---|---|---|---|
| GET | `/` | | the UI |
| GET | `/api/agents` | | `[{role, title, model, purpose}]` |
| POST | `/api/runs` | `{"incident": "..."}` | 202 with the run |
| GET | `/api/runs/{id}` | | 200 with the run |

A run:

```json
{
  "id": "6a6da8b678bc",
  "state": "running | done | failed",
  "steps": [{"role": "timeline", "model": "haiku", "state": "pending | running | done | failed | skipped", "output": "...", "seconds": 6.5}],
  "postmortem": "# markdown when done"
}
```

Errors are `{"error": "..."}` with 400 (bad input), 404 (unknown run or path) or 502 (agent failure, shown on the step).

Config comes from env: `PORT` (8097), `FAST_MODEL` (haiku), `SMART_MODEL` (sonnet), `AGENT_TIMEOUT_SECONDS` (180).

## Key data structures and design decisions

- `Run` and `Step` are frozen dataclasses. The repository swaps a whole new `Run` under a lock, so four threads can update one run without torn state.
- `AgentSpec` holds role, title, model tier and system prompt. The service, the API and the UI all read the same `SPECS` tuple.
- `LanguageModel` is a `Protocol`. Tests use a fake model, and a barrier based test proves the analysts really run in parallel.
- The agents-sdk runner is injectable, so the POC keeps the SDK command builder and only replaces how the process is started (cwd, env, timeout).
- Runs live in memory. Restarting the server drops them. That is fine for a POC.

| File | Job |
|---|---|
| `src/postmortem/agents.py` | the four agent specs and prompts |
| `src/postmortem/service.py` | fan out, merge, failure rules |
| `src/postmortem/llm.py` | agents-sdk call with the isolated subscription runner |
| `src/postmortem/api.py` | ASGI routes and error mapping |
| `src/postmortem/domain.py` | Run, Step, states, validation |
| `src/postmortem/static/index.html` | the UI |

## How to run the app/tests

You need `uv` and the `claude` CLI logged in with your Claude subscription.

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/ui.sh
./scripts/unit-test.sh
./scripts/e2e-test.sh
./scripts/stop-all.sh
```

`e2e-test.sh` makes four real `claude -p` calls through the running server and uses your subscription quota. Output of a real run:

```
timeline    done     haiku    6.5s
root_cause  done     sonnet   6.7s
actions     done     haiku    7.0s
editor      done     sonnet   13.2s
postmortem has 3920 chars
```

## Printscreens

Agents running: the sample incident is loaded, the three analysts run at the same time and the editor waits.

![Agents running](printscreens/1-agents-running.png)

Finished postmortem: all four agents are done with their times, and the editor output is rendered with timeline, 5 whys and action item tables. Each card has the raw output of its agent.

![Postmortem](printscreens/2-postmortem.png)

How it works tab: the flow from notes to analysts to editor, with the live model of each agent and the steps behind it.

![How it works](printscreens/3-how-it-works.png)

## Skills used

These Claude Code skills were used to build this POC:

| Skill | Used for |
|---|---|
| `stacks-skill` | python stack: Python 3.15, uv, ty, Granian, module layout, centralized logging, config and errors |
| `scripts-skill` | the `scripts/` folder and `scripts/ports.env` |
| `readme-skill` | this README, the hand-drawn diagram and the printscreens |
| `git-gh-skill` | the local commit message format, no push |
| `prose-llm-talk` | how progress and summaries were reported while building |

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs dependencies and checks the claude CLI |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Syncs, runs ty and builds the wheel |
| `./scripts/start-all.sh` | Starts the app and prints its full link |
| `./scripts/status.sh` | Shows the app port as UP or DOWN |
| `./scripts/test-all.sh` | Runs unit and e2e tests |
| `./scripts/unit-test.sh` | Runs the pytest suite |
| `./scripts/e2e-test.sh` | Runs one real postmortem through the running app |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops the app |

Ports are declared in `scripts/ports.env` (app on 8097).

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/status.sh
./scripts/ui.sh
./scripts/stop-all.sh
```
