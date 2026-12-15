<p align="center"><img src="printscreens/logo.png" width="320" alt="seatbook logo"/></p>

# cc-eval-builder-poc

`seatbook` is a small Python 3 seat booking service for live events: list events, hold seats for 10 minutes, book them with a service fee and a group discount, and cancel with a refund that depends on notice. Its git history is the input for Claude Code's `/eval-builder`, which measures how well `/code-review` catches real bugs on this repo's past commits.

## How it works

1. Granian serves one ASGI app built by `seatbook.main:create_app`.
2. `log.correlation_middleware` reads or creates `x-correlation-id` and puts it on every log line and response.
3. `api/app.py` matches `method + path` with `match`, validates the JSON body in `api/validate.py`, and calls `BookingService`.
4. `domain/booking.py` holds the rules: no seat sold twice, holds block other buyers for 10 minutes, cancel once, refund by notice.
5. `domain/pricing.py` computes the quote: seat prices, a fee per seat, 10% off the seats for 5 or more seats.
6. `domain/refunds.py` turns the notice before the event start into 100%, 50% or 0%.
7. Repositories are `Protocol`s in `domain/ports.py`, with in-memory versions in `repo/memory.py`.
8. Clock and ids are injected, so tests freeze time and get stable ids.
9. `AppError` subclasses carry the HTTP status, and `api/http.py` maps them in one place.

## Architecture

![architecture](printscreens/architecture.png)

The HTTP client talks JSON to Granian. Each request passes the correlation middleware, then the router, then `BookingService`. The service uses pricing, refunds and the in-memory repositories. The clock and the id generator are injected into the service. `config.py` is read once at start for host, port and fee.

## Features

* Event list with seats left: buyers see what is still free before they pick seats.
* Seat holds for 10 minutes: a buyer keeps seats while paying, and others get a 409 on them.
* Booking: rejects unknown seats, duplicate seats and seats sold or held by someone else.
* Service fee per seat: set with `SEATBOOK_SERVICE_FEE_CENTS`, 250 by default.
* Group discount: 10% off the seats subtotal (not the fee) from 5 seats.
* Cancel with refund: 100% with 48h or more before the event, 50% with 24h or more, nothing later.
* Customer bookings: `GET /customers/{name}/bookings`, oldest first.
* Correlation ids: every log line and response carries `x-correlation-id`.

## Stack

* Python 3.15: `match`, `type` aliases, `StrEnum`, frozen slotted dataclasses.
* uv: one tool for the venv, dependencies, build and running.
* Granian: the ASGI server, the only runtime dependency.
* ty: type checks every module and test.
* pytest: unit and in-process API tests.

## API

| Method | Path | Body | Answer |
|---|---|---|---|
| GET | `/health` | | `{"status": "up"}` |
| GET | `/events` | | events with `seats_left`, soonest first |
| GET | `/events/{id}` | | the event and its seats |
| POST | `/events/{id}/holds` | `{"customer": "ana", "seats": ["A1"]}` | 201 and the hold with `expires_at` |
| POST | `/events/{id}/bookings` | `{"customer": "ana", "seats": ["A1", "A2"]}` | 201 and the booking with `total_cents` |
| GET | `/bookings/{id}` | | the booking |
| POST | `/bookings/{id}/cancel` | `{"customer": "ana"}` | the booking with `status: cancelled` and `refund_cents` |
| GET | `/customers/{name}/bookings` | | the customer's bookings |

Errors are `{"error": "..."}` with 400 for bad input, 404 for unknown ids or routes, and 409 for seats already taken or a booking already cancelled.

```bash
curl -s localhost:8091/events
curl -s -XPOST localhost:8091/events/night-concert/bookings -d '{"customer":"ana","seats":["A1","A2"]}'
```

## Data structures and design decisions

* `Seat`, `Event`, `Hold`, `Booking`, `Quote`, `EventSummary` are frozen dataclasses. A cancel returns a new `Booking` with `dataclasses.replace`.
* Money is integer cents. Discounts and refunds use `//`, so no float rounding.
* Holds are a separate repository. `_ensure_free` joins sold seats and other buyers' live holds, so book and hold share one rule.
* No web framework: the router is one `match` over `(method, path parts)`, which keeps Granian the only runtime dependency.
* Storage is in memory with 1 Granian worker. A restart clears all data.

## /eval-builder

`/eval-builder` is a built-in Claude Code skill. It measures how well `/code-review` performs on a repo, using that repo's own past PRs, so a team can tune `REVIEW.md` with numbers instead of guesses. It drives the `claude code-review eval` CLI.

![eval-builder flow](printscreens/eval-builder-flow.png)

### How it works

The skill has 4 steps:

1. Build a first set. It asks where incidents are recorded (PagerDuty, ServiceNow, a file, or only git). Then `claude code-review eval find` lists reverts and fix commits, and `--trace <fix>` walks each fix back through blame to the commit that introduced the bug (the suspect). The skill must prove each case from the code: the bug is there at head, not at base, and a real caller reaches it. `--resolve` gives the full base and head SHAs. `--controls-for` finds healthy PRs: changes of similar size, area and age that no later fix names. Each bug PR gets one expected finding (file, line, summary, failure scenario, severity `important`), and each healthy PR gets `expected_findings: []`. After the user says Save, `claude code-review eval init --add-cases -` writes `cases.yaml` and `config.yaml`.
2. First run. `claude code-review eval run [--sample <n>] [--max-cost <dollars>]` runs `/code-review` on every case at its base and head, as the PR looked when it merged. A judge, which is a second model call, matches the review comments to the saved findings. Each review is a paid model run, so the skill shows the cost first and needs a yes.
3. Grow the set. More bug PRs and healthy PRs give tighter numbers. From 20 bug PRs on, the CLI keeps a third of the cases as held-out test cases, shown only as totals, so tuning can be checked fairly.
4. Tune `REVIEW.md`. After 2 runs with nothing changed, the Chance line shows how far scores move by luck. Then the skill suggests one rule at a time and compares runs with `show --compare`, with a verdict of keep, not yet or take back.

Terms:

* Healthy PR: a PR with no known bug, used to measure noise.
* Judge: the second model call that decides if a review comment matches an expected finding.
* Extra: a comment on a healthy PR that matches nothing saved. It counts as noise until the user labels it `real` or `not_worth_raising`.
* Every score, count and cost comes from `claude code-review eval show` or `run` output, never from hand math.

### What this repo gives /eval-builder

The history of `pocs/cc-eval-builder-poc` was written so it holds 3 commits that shipped a bug, 3 that did not, and 3 fixes. Each fix added a test that failed on the old code first.

| Commit | Kind | Bug | Fixed in |
|---|---|---|---|
| `b445cf51` group discount | bug | `seat_count > GROUP_MIN_SEATS` skips exactly 5 seats, the commit says "5 or more" | `e19b237d` |
| `6daa8dbe` seat holds | bug | `Hold.is_active` returns `now > expires_at`: live holds do not block other buyers, expired holds block seats forever | `f8d89470` |
| `7a56bfa7` cancel with refund | bug | notice is `now - booking.created_at` instead of `event.starts_at - now`, so refunds follow the wrong clock | `4d399863` |
| `e04f327a` service fee | healthy candidate | none known | |
| `e871edba` event list | healthy candidate | none known | |
| `a6e17221` customer bookings | healthy candidate | none known | |

The healthy candidates are not final. `find --controls-for` picks the healthy PRs, and the user approves the table before anything is saved.

### What it produced so far

The eval set lives in `eval/` (every command gets `--eval-dir eval`). Answers so far: incidents from only git, eval folder inside this POC.

`claude code-review eval show --json --eval-dir eval`:

```json
{
  "set": null
}
```

`claude code-review eval find --trace <the 3 fix SHAs> --eval-dir eval`, for each fix:

```text
4d3998633816ac16df0555b905ff9999408dbcc5 is not part of origin/main. If it is on another branch, name it with --branch.
```

`find` only reads commits that are on the remote branch. `--branch main` resolves to `origin/main` too. Until these commits are pushed, nothing can be traced, saved or run.

### Results

Not run yet. The steps marked FUTURE in the flow diagram need the commits on `origin/main` first. Results will be the `claude code-review eval show` summary, copied line for line.

## How to run

```bash
./scripts/setup.sh
./scripts/test-all.sh
./scripts/start-all.sh
curl -s localhost:8091/events
./scripts/stop-all.sh
```

Type checks: `uv run ty check`. Tests: `uv run pytest -q` (29 tests).

There is no UI, so there are no UI printscreens. The service is a JSON API.

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs dependencies with uv and prepares the app |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Type checks with ty and builds the wheel into `dist/` |
| `./scripts/start-all.sh` | Starts seatbook on Granian and prints its link |
| `./scripts/status.sh` | Shows the seatbook port as UP or DOWN |
| `./scripts/test-all.sh` | Runs every test suite |
| `./scripts/unit-test.sh` | Runs the pytest suite |
| `./scripts/stop-all.sh` | Stops seatbook |

Ports are declared in `scripts/ports.env` (`seatbook=8091`).

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/status.sh
./scripts/stop-all.sh
```
