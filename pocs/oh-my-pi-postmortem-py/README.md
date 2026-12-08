<p align="center"><img src="assets/logo.png" width="620" alt="oh-my-pi Postmortem"></p>

# oh-my-pi Postmortem

A Python POC that drives [oh-my-pi](https://github.com/can1357/oh-my-pi) (`omp`) as its agent engine. Paste raw incident notes, chat lines, alerts and log lines. Four omp agents turn them into one blameless postmortem with a summary, impact, timeline, 5 whys root cause, action items and lessons learned. omp signs in to Anthropic with your Claude subscription (OAuth, `/login` in omp), so no API key is read or needed. If you can't use omp, `ENGINE=claude` runs the same agents through the agents-sdk `ClaudeCodeAgent` (`claude -p`) on the same subscription.

## How it Works?

1. The UI sends the notes to `POST /api/runs`. The server validates them (40 to 20000 chars) and returns a run id at once.
2. A background thread starts three analyst agents in parallel: timeline (haiku), root cause (sonnet) and action items (haiku).
3. Each agent starts its own `omp --mode rpc` process in an empty temp folder with `--no-tools --no-extensions --no-skills --no-rules --no-context-files --no-session` and its own `--system-prompt`, so omp acts as a plain model.
4. Python talks to omp in JSON lines over stdin and stdout: wait for `ready`, send `prompt`, read events until the matching `prompt_result`, then send `get_last_assistant_text` for the answer.
5. `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` are removed from the child env, so omp can only use your OAuth subscription login.
6. When all three reports are in, the editor agent (sonnet) reads the notes plus the three reports and writes the final postmortem. The notes win when a report disagrees with them.
7. If any analyst fails, the editor is skipped and the run is marked failed. The UI polls `GET /api/runs/{id}` every second and shows each agent's state, model, time and raw output.

## Architecture

<p align="center"><img src="assets/architecture.png" width="900" alt="Architecture"></p>

## Features

- oh-my-pi over RPC: a stdlib Python client for omp's JSON lines protocol, no SDK and no extra library.
- Subscription only: omp uses the Anthropic OAuth login, and API key variables are stripped from the child process.
- Plain model mode: no tools, no extensions, no skills, no rules, no context files, empty cwd, so your repo and home config do not change the answers.
- Parallel analysts: the three reports cost the time of the slowest one, not the sum.
- Model per job: haiku for extraction, sonnet for reasoning and the final write up, set in one place.
- Fallback engine: `ENGINE=claude` swaps omp for the agents-sdk `ClaudeCodeAgent` without touching the rest of the code.
- Fail loud: a missing `omp`, a failed login, a timeout or an empty answer shows up as a red agent with the reason, and the editor is skipped.
- How it works tab: the UI explains the flow, shows the active engine and reads the live model of each agent from the API.

## Stack

- Python 3.15: the language from the python stack.
- uv: installs, locks and runs everything.
- Granian: serves the plain ASGI app, no web framework needed.
- oh-my-pi (`omp`): the default agent engine, driven with `--mode rpc`.
- agents-sdk (Python): the fallback `ClaudeCodeAgent`, pulled in as a local path dependency in `pyproject.toml`.
- ty: static type check, part of the build.
- pytest: unit, API and RPC protocol tests (with a fake `omp` process).
- Vanilla HTML, CSS and JS: one file UI with a small markdown renderer, no frontend build.

## Install oh-my-pi and log in

```bash
brew install can1357/tap/omp
omp
```

Inside omp run `/login`, pick Anthropic, and sign in with your Claude account. Then `./scripts/setup.sh` passes.

## Contracts/APIs

| Method | Path | Body | Answer |
|---|---|---|---|
| GET | `/` | | the UI |
| GET | `/api/engine` | | `{"engine": "omp"}` or `"claude"` |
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

Config comes from env: `ENGINE` (omp or claude, default omp), `OMP_BINARY` (omp), `PORT` (8097), `FAST_MODEL` (haiku), `SMART_MODEL` (sonnet), `AGENT_TIMEOUT_SECONDS` (180). Model names go to `omp --model` unchanged, and omp matches `haiku` and `sonnet` against its model catalog.

The omp RPC conversation for one agent:

```
< {"type":"ready","protocolVersion":1}
> {"id":"prompt-1","type":"prompt","message":"Incident notes: ..."}
< {"id":"prompt-1","type":"response","command":"prompt","success":true}
< ... agent_start, message_update, agent_end events ...
< {"type":"prompt_result","id":"prompt-1","status":"completed"}
> {"id":"text-1","type":"get_last_assistant_text"}
< {"id":"text-1","type":"response","success":true,"data":{"text":"| Time | Event | ..."}}
```

## Key data structures and design decisions

- `Run` and `Step` are frozen dataclasses. The repository swaps a whole new `Run` under a lock, so four threads can update one run without torn state.
- `AgentSpec` holds role, title, model tier and system prompt. The service, the API and the UI all read the same `SPECS` tuple.
- `LanguageModel` is a `Protocol`. Tests use a fake model, and a barrier based test proves the analysts really run in parallel.
- `LanguageModel` has two implementations picked by `ENGINE` in `main.py`: `OmpRpcModel` (omp RPC) and `ClaudeSubscriptionModel` (agents-sdk with an injected isolated runner).
- One omp process per agent call keeps the parallel agents independent. It costs omp startup time on every call. A long lived omp per role would be faster.
- A timer kills a hung omp at `AGENT_TIMEOUT_SECONDS`, and omp stderr is attached to the error.
- Runs live in memory. Restarting the server drops them. That is fine for a POC.

| File | Job |
|---|---|
| `src/postmortem/agents.py` | the four agent specs and prompts |
| `src/postmortem/service.py` | fan out, merge, failure rules |
| `src/postmortem/omp.py` | oh-my-pi RPC client |
| `src/postmortem/llm.py` | agents-sdk fallback with the isolated subscription runner |
| `src/postmortem/config.py` | settings and the engine switch |
| `src/postmortem/api.py` | ASGI routes and error mapping |
| `src/postmortem/domain.py` | Run, Step, states, validation |
| `src/postmortem/static/index.html` | the UI |

## How to run the app/tests

You need `uv` and `omp` logged in with your Claude subscription (or the `claude` CLI for `ENGINE=claude`).

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/ui.sh
./scripts/unit-test.sh
./scripts/e2e-test.sh
./scripts/stop-all.sh

ENGINE=claude ./scripts/setup.sh
ENGINE=claude ./scripts/start-all.sh
```

`e2e-test.sh` makes four real agent calls through the running server and uses your subscription quota. Output of a real run with `ENGINE=claude`:

```
timeline    done     haiku    6.5s
root_cause  done     sonnet   6.7s
actions     done     haiku    7.0s
editor      done     sonnet   13.2s
postmortem has 3920 chars
```

## Printscreens

How it works tab with the oh-my-pi engine: the flow from notes to analysts to editor, the live model of each agent, and the RPC steps.

![How it works](printscreens/3-how-it-works.png)

oh-my-pi engine without omp installed: every analyst turns red with the reason, the editor is skipped, and no postmortem is made from missing reports.

![omp not installed](printscreens/4-omp-not-installed.png)

Agents running with `ENGINE=claude`: the three analysts run at the same time and the editor waits.

![Agents running](printscreens/1-agents-running.png)

Finished postmortem with `ENGINE=claude`: all four agents are done with their times, and the editor output is rendered with timeline, 5 whys and action item tables.

![Postmortem](printscreens/2-postmortem.png)

## Skills used

These Claude Code skills were used to build this POC:

| Skill | Used for |
|---|---|
| `stacks-skill` | python stack: Python 3.15, uv, ty, Granian, module layout, centralized logging, config and errors |
| `scripts-skill` | the `scripts/` folder and `scripts/ports.env` |
| `readme-skill` | this README, the hand-drawn diagram and the printscreens |
| `git-gh-skill` | the local commit message format, no push |
| `prose-llm-talk` | how progress and summaries were reported while building |
| `playwright-skill` rules | printscreens from the app viewport only, through the Playwright MCP browser |

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs dependencies and checks `omp` (or `claude` with `ENGINE=claude`) |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Syncs, runs ty and builds the wheel |
| `./scripts/start-all.sh` | Starts the app with `ENGINE` (default omp) and prints its full link |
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
