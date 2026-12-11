# AEL POC: seat booking that cannot sell a seat twice

A concert seat booking app (Node.js, no runtime libraries) whose architecture and business rules are written in [AEL](https://ael.sh/), the Agentic Engineering Language. AEL is a typed spec in `.ael/` that is bound to the real code and tests. `ael check` fails the build when code breaks a declared boundary, when a bound function disappears, or when a test that guards a rule is changed without review.

The rule that matters here: **a seat is sold once**. The spec says which code may touch the seat map, which tests prove the rule, and why the design looks the way it does.

## How it works

1. A fan picks up to 6 seats in the browser and clicks Hold.
2. `POST /api/holds` reaches `backend/src/server.js` (component `api`), which only parses HTTP and calls the booking engine.
3. `backend/src/booking.js` (component `booking`) validates the request, frees expired holds, and marks the seats held. All seats or none.
4. The fan confirms within the hold time (120s by default). The seats become sold and an order is created.
5. If the hold expires, the next booking call frees its seats and the confirm returns 410.
6. `.ael/system.k` declares the 4 components, what each one may not import, 3 invariants, 5 operations with their errors, 2 decisions with rejected alternatives, and 1 assumption.
7. `impl.Bind` ties each entity to code symbols (`Booking::holdSeats`) and to the tests that prove it (`booking::a_seat_is_never_sold_twice`).
8. `ael lock` writes `.ael/ael.lock` with hashes of every bound signature and test. `ael check` compares code, spec and lock.

## Architecture

![architecture](printscreens/architecture.png)

The black lines are the allowed calls. The red dashed lines are imports the spec forbids; `ael check` fails if code adds one. The blue and green lines show how the spec is bound to code and tests through the lock.

## Features

* Seat hold with time to live: seats return to free on their own, so abandoned carts do not block sales.
* All-or-nothing holds: a group never ends up with half its seats.
* Confirm and release: a hold becomes an order, or goes back to the pool.
* Live seat map: the UI polls every 2 seconds, so a second browser sees holds and sales.
* AEL boundaries: `api` may not import `store`, `ui` may not import `booking` or `store`, `booking` and `store` may not import `api`.
* AEL bound invariants: each invariant names the tests that prove it, so weakening one of those tests fails `ael check`.
* AEL edit contracts: `./scripts/ael.sh contract backend/src/server.js` tells an agent or a person what must stay true before editing a file.

## Stack

* Node.js 20+: HTTP server, static files and tests with `node:http` and `node:test`, zero runtime dependencies.
* Plain HTML and JavaScript UI: no build step needed for a single page.
* `@0xff-ai/ael` 0.1.0 (dev dependency): the AEL CLI that checks, locks and explains the spec.
* Bash scripts: one way to set up, start, test and stop the app.

## API

| Method | Path | Body | Success | Errors |
|---|---|---|---|---|
| GET | `/api/seats` | | 200 `{ seats: [{id, status}], holdTtlMs }` | |
| GET | `/api/orders` | | 200 `[{ id, seats, customer, soldAt }]` | |
| POST | `/api/holds` | `{ seats: ["A1","A2"], customer: "alice" }` | 201 `{ id, seats, customer, expiresAt }` | 400 bad input or unknown seat, 409 seat not free |
| POST | `/api/holds/{id}/confirm` | | 201 `{ id, seats, customer, soldAt }` | 404 unknown hold, 410 hold expired |
| DELETE | `/api/holds/{id}` | | 204 | 404 unknown hold, 410 hold expired |

Errors are JSON: `{ "error": "SeatUnavailable", "message": "seats not free: A1" }`.

## The AEL spec

All of it is in `.ael/system.k`. The parts that do the most work:

```kcl
ael.Invariant("seat_sold_once") {
    category = "safety"
    title = "A seat is sold once"
    statement = "A seat appears in at most one order, and a sold seat never goes back to free or held."
    scope = [ref.component("booking"), ref.component("store").state("seat_map")]
    assumes = [ref.assumption("single_server_process")]
}

ael.Component("api") {
    uses = [ael.Use(ref.component("booking")) { purpose = "Every seat change goes through booking operations." }]
    forbids = [ael.Forbid(ref.component("store")) {
        reason = "Writing the seat map from a handler skips the hold checks and can sell a seat twice."
        per = [ref.invariant("seat_sold_once")]
    }]
}

impl.Bind(ref.invariant("seat_sold_once")) {
    verified_by = [
        impl.symbol("booking::a_seat_is_never_sold_twice")
        impl.symbol("booking::random_hold_confirm_and_release_runs_never_sell_a_seat_twice")
        impl.symbol("api::parallel_holds_on_one_seat_give_exactly_one_winner")
    ]
}
```

What `ael check` catches in this repo, proven by `./scripts/arch-test.sh` on a throwaway copy:

| Change | Rule that fails |
|---|---|
| `server.js` imports `store.js` | `arch/forbidden-dep`, with the reason and the invariant it protects |
| `frontend/app.js` imports `booking.js` | `arch/forbidden-dep` |
| The double-sell test gets its assertion replaced by `assert.ok(true)` | `drift/verifier-modified` |
| `Booking::holdSeats` is renamed | `bind/broken-anchor` |

Useful commands:

```bash
./scripts/ael.sh check --strict --depth
./scripts/ael.sh map
./scripts/ael.sh contract backend/src/server.js
./scripts/ael.sh inspect seat_sold_once
./scripts/ael.sh lock
```

## Design decisions

* In-memory seat map in one process. Each booking call is synchronous, so the "is it free" check and the write happen as one step and no lock is needed. Rejected: database row locks (setup with no gain at this size) and an `await` between check and write (two requests could both see the seat free). This rests on the assumption that one process serves a venue, and the spec records it as `single_server_process`.
* Lazy expiry. Expired holds are freed at the start of each booking call, not by a timer. A seat is never shown held after its hold ran out, and tests move time with an injected clock instead of sleeping.
* The booking engine is a class. AEL indexes class methods as `Booking::holdSeats`; functions nested inside a factory are not indexed, so they cannot be anchored.
* Error codes live in the booking engine; only `server.js` maps them to HTTP status.

## Tests

| Kind | File | What it proves |
|---|---|---|
| Unit | `backend/test/booking.test.js` | no double sale, all-or-nothing holds, expiry at the exact millisecond, release, bad input changes nothing, 3000 random seeded operations never sell a seat twice |
| Integration | `backend/test/api.test.js` | 25 parallel holds on one seat give 1 winner and 24 409s, hold and confirm, 410 after expiry, bad input is 4xx not 500, UI is served |
| Architecture | `scripts/arch-test.sh` | the spec matches the code, and 4 injected violations are each caught by the expected AEL rule |

## How to run

Requires Node.js 20 or newer and `lsof`.

```bash
./scripts/setup.sh
./scripts/start-all.sh
./scripts/ui.sh
./scripts/test-all.sh
./scripts/stop-all.sh
```

The hold time can be changed with `HOLD_TTL_SECONDS=30 ./scripts/start-all.sh`.

## Printscreens

### 1. Seat map
![seat map](printscreens/1-seat-map.png)

Alice bought A3 to A5, Bob bought B6 and B7 (red, sold). Carol holds C4 and C5 (yellow) and has not confirmed yet.

### 2. Seats picked
![seats picked](printscreens/2-seats-picked.png)

Dana typed a name and picked D3 and D4 (blue). Nothing is reserved yet; picking only happens in the browser.

### 3. Hold with countdown
![hold countdown](printscreens/3-hold-countdown.png)

Dana clicked Hold. The server created hold H4, D3 and D4 turned yellow for every visitor, and the panel counts down the 120 seconds left to confirm.

### 4. Order confirmed
![order confirmed](printscreens/4-order-confirmed.png)

Dana confirmed. D3 and D4 are sold and order O3 shows in the list.

### 5. Seat taken by someone else
![seat taken](printscreens/5-seat-taken-error.png)

Dana picked E1 and E2, but another fan held E2 first. The hold fails with `seats not free: E2`, and E1 stays free: the hold takes all seats or none.

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Checks Node.js 20+, installs the AEL CLI from `package.json` |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Syntax checks every backend file |
| `./scripts/build-frontend.sh` | Syntax checks the frontend script and checks the page exists |
| `./scripts/start-all.sh` | Starts the server and prints the full link of the UI and the API |
| `./scripts/status.sh` | Shows the server port as UP or DOWN |
| `./scripts/test-all.sh` | Runs every test suite |
| `./scripts/unit-test.sh` | Runs the booking engine unit tests |
| `./scripts/integration-test.sh` | Runs the HTTP API tests against a real server on a random port |
| `./scripts/arch-test.sh` | Runs `ael check --strict --depth` and proves 4 injected violations fail it |
| `./scripts/ael.sh` | Runs the AEL CLI with any arguments |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops the server |

Ports are declared in `scripts/ports.env` (server on 8091, UI and API on the same port).

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/status.sh
./scripts/ui.sh
./scripts/stop-all.sh
```
