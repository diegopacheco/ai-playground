<p align="center"><img src="frontend/public/logo.svg" alt="Rattle Fun logo" width="120"/></p>

# Rattle Fun

An elevator controller whose safety and progress are proved with Anthropic's Rattle toolchain. The web UI animates the elevator, shows every proof and its live verdict, plants 5 bugs and shows that the checker refuses each one, and lists what is guaranteed and what is not.

## What is Rattle

Rattle is a research-preview programming language that Anthropic released on 2026-12-17 ([github.com/anthropics/rattle](https://github.com/anthropics/rattle), Apache-2.0). It looks like Rust, but it is dependently typed: every function can carry a contract, and the compiler refuses to build the program until the contract is proved.

- Contracts are `requires` (what the caller must prove) and `ensures` (what the function promises). They are written in AnTT, Rattle's proof assistant.
- AnTT is a cubical type theory with Agda-like syntax and a small kernel that re-checks every proof term. Tactics such as `omega`, `grind` and `simp` are terms, not scripts.
- The compiler lowers Rattle to MIR, which has formal semantics, and turns each contract into proof goals over MIR. Its verified backends then carry those proofs down to the bytes of an x86-64 Linux executable.
- Overflow, out of bounds indexing, division by zero and NaN floats are proof goals, not run-time checks. `#[total]` adds a proof that the function ends and never panics.
- The compiler is written in Rattle and bootstraps from AnTT.

### How it works

1. You write the code (`src/*.rt`), the vocabulary for contracts (`specs/*.antt`) and the proofs (`proofs/*.antt`).
2. The compiler generates one goal for each contract clause, each `+`, each index and each loop. The default tactic closes the routine ones.
3. You answer the rest with loop invariants, measures and small lemmas.
4. `bazel build` succeeds only when AnTT accepts every goal. The backend's theorem then says that the executable meets the contract on a formal model of x86-64 and Linux.

### The proofs and checks it gives

| Check | What it rules out |
|---|---|
| Memory safety, also inside `unsafe` | use after free, out of bounds, data races |
| Arithmetic goals | overflow, division by zero, NaN |
| `ensures` contracts | wrong results, for every input |
| `#[total]`, `#[never_panics]` | panics and endless loops |
| Leveled locks | deadlocks |
| IO clauses | system calls a function did not declare |
| Verified backend | a compiler bug that changes what the program does |

### Why it is good

- It closes the gap between "the algorithm is proved" and "the binary is proved". Most tools stop at the source code.
- It is built for code written by AI models. A model can write the code and the proof, and the checker decides. The checker does not trust the model.
- Anthropic's sample programs include a verified zlib, about 1.5x as fast as libdeflate in its preliminary benchmark, and a verified ray tracer. Proofs do not have to make code slow.

### Pros

- Proofs cover every input, not only the cases a test author thought of.
- The trusted base is small and written down in a threat model.
- Rust-like syntax, plus a Rust dialect that gets memory-safety proofs with no proof effort.
- AnTT can also run definitions (`antt nf`). This POC uses that to drive its animation.

### Cons

- Research preview: not maintained, not security audited, known holes. Not for production.
- Only x86-64 Linux with AVX2. No macOS and no arm64. No prebuilt binary.
- Bootstrapping the compiler takes 4 to 6 hours on 12 cores with 32 GiB. Under Rosetta on a Mac it takes longer.
- Proofs end at a model of x86 and Linux. That model is tested against real machines, not proved.
- You prove what the contract says. A weak contract can still pass, so read the contracts.
- AnTT is new, and its syntax is not Lean's or Agda's.

### Use cases

- Safety controllers: elevators, interlocks, medical pumps, rail signals.
- Parsers and decompressors that read untrusted input.
- Small compilers and interpreters, proved against a reference interpreter.
- Kernels, drivers and allocators.
- Reviewing code written by AI: ask the model for the proof, and let the checker decide.

## How this POC works

1. `antt/src/Elevator.antt` models the car as `st floor doorsOpen queue`. A shared `decide` function either closes the doors, moves one floor toward the next call, or opens and serves the call. `step` applies it.
2. `antt/src/Guarantees.antt` holds 7 theorems about `step`, built from 7 helper lemmas. AnTT accepts all of them with no holes and no axioms.
3. The Bun backend copies the model into a temporary folder for each request and runs `antt report`, which gives one JSON verdict per declaration.
4. For the bugs tab, it plants each bug from `antt/variants.json` into a copy and re-runs the same proofs. A bug counts as caught only if AnTT refuses the file and the guarantee it violates is among the ones no longer proved.
5. For the animation, it writes a scenario file and runs `antt nf`, so the checker itself computes each state of the run with the proved `step`.
6. `rattle/elevator` is the same controller as a Rattle crate, with contracts that point at the same `decide`. It is checked by `scripts/rattle-check.sh` once the Rattle compiler finishes bootstrapping in podman.

## Architecture

![architecture](docs/architecture.png)

## Features

- Ride the elevator: queue calls, run the proved step function, watch the car and the doors move.
- Live monitors: the 5 safety guarantees are re-checked on every step that the animation plays.
- Proofs tab: each theorem with its plain-English meaning, AnTT statement, proof, checker steps and kernel time, checked fresh on each visit.
- Bugs tab: 5 planted bugs, each refused, with the first refusal message from the checker.
- Guarantees tab: what is proved, what the proofs rest on, and what is not guaranteed.
- Rattle tab: the Rattle crate with contracts and the live status of the compiler bootstrap.

## Guarantees proved

| # | Theorem | Meaning |
|---|---|---|
| G1 | `doors-closed-while-moving` | If the doors are open, the next step keeps the car on the same floor |
| G2 | `opens-in-place` | If a step opens the doors, the car did not move in that step |
| G3 | `one-floor-at-a-time` | The floor changes by at most 1 per step |
| G4 | `never-leaves-the-shaft` | A car and calls on floors 0 to 4 stay on floors 0 to 4 |
| G5 | `never-drops-a-request` | The queue is unchanged, or only its head is removed, at that floor, with doors open |
| G6 | `serves-the-next-call` | From closed doors, the next call is served in exactly distance + 1 steps |
| G7 | `serves-after-closing` | From open doors, it is served in distance + 2 steps |

## Stack

- Rattle, at a pinned commit: the language and toolchain this POC is about.
- AnTT, built natively for arm64: checks the proofs in about half a second.
- Bun 1.5 and TypeScript 7: backend server and tests, no web framework.
- React 19, Vite and TanStack Router, Query, Table and Form: the UI, from the TS stack.
- podman, with an x86-64 Ubuntu container under Rosetta: the only way to run the Rattle compiler on a Mac.

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/api/proofs` | `{verdict, ms, guarantees[], lemmas[]}`, one entry per declaration with status, errors, steps and kernel time |
| GET | `/api/variants` | one result per planted bug: `refused`, `broken[]`, `expectedBroken`, `firstError` |
| POST | `/api/simulate` | body `{floor, doorsOpen, calls[]}`, floors 0 to 4, up to 8 calls. Returns the trace computed by `antt nf`. Bad input gets 400 |
| GET | `/api/rattle` | podman container state, bootstrap progress and the last Rattle check |
| GET | `/api/sources` | the AnTT model and the Rattle crate as text |
| GET | `/api/health` | `{ok: true}` |

## Design decisions

- The proofs are about `decide` and `step` themselves, and the animation runs that same `step` through `antt nf`. No second TypeScript copy of the logic drives the car.
- Each request works in its own copy of the model under `.run/work`, so planting a bug never touches the real files, and parallel requests do not clash.
- Liveness is stated as an exact equation, `run (suc (dist f t)) s ≡ st t true rest`, proved by induction on the distance. It is stronger than "eventually".
- Each bug names the guarantee it must break. "Refused" alone is not enough to count it as caught.
- `test-all.sh` prints how many tests ran and fails when the count is 0.

## How to run

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/ui.sh
./scripts/test-all.sh
./scripts/stop-all.sh
```

To get real Rattle verdicts (x86-64 only, hours):

```bash
./scripts/rattle-bootstrap.sh
./scripts/status.sh
./scripts/rattle-check.sh
```

On Apple silicon, podman uses qemu for x86-64 by default, and `rustc` crashes under it. Rosetta must be active in the podman machine. Podman turns it off on VM kernels 6.13 and newer. You can turn it on with `podman machine ssh sudo touch /etc/containers/enable-rosetta`, then `podman machine stop && podman machine start`.

Test output:

```
tests started
proofs checked: 27 declarations admitted, 0 refused, no holes
unit tests passed: 24 (16 backend, 8 frontend)
integration tests passed: 11 (real AnTT: proofs, 5 planted bugs, simulations)
tests passed
```

## Screenshots

### Ride the elevator, mid-run
![elevator running](printscreens/01-elevator-running.png)
The Zig zag preset starts at floor 2 with calls 4, 0, 3, 1. At step 5 the car is going down to floor 3. The lit buttons show the order of the remaining calls. On the right, all 5 guarantees have held on the 5 steps played so far.

### Full trace
![elevator trace](printscreens/02-elevator-trace.png)
After 20 steps every call was served in order, and each was served with the doors open at its floor. Each row is a state that AnTT computed with the proved `step`.

### Proofs
![proofs](printscreens/03-proofs.png)
AnTT accepts 7 of 7 guarantees and 7 of 7 helper lemmas in about 0.5 s. Each card shows the meaning, the AnTT statement and the proof with its cost. The table lists the helper lemmas.

### Bugs it catches
![bugs](printscreens/04-bugs-caught.png)
5 of 5 planted bugs are refused. Each card shows the diff, the guarantee it must break (red when it broke), every declaration that is no longer proved, and the checker's first refusal.

### What is guaranteed
![guarantees](printscreens/05-guarantees.png)
What is proved for every state, what the proofs rest on, and what is not guaranteed.

### Rattle code
![rattle](printscreens/06-rattle.png)
The status of the Rattle compiler bootstrap in podman, and the Rattle crate: `decide` with `requires` and `ensures`, `travel` with its loop invariant and measure.

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Clones Rattle at the pinned commit, builds AnTT, installs dependencies |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Typechecks the backend |
| `./scripts/build-frontend.sh` | Builds the frontend |
| `./scripts/start-all.sh` | Starts every service and prints the full link of each one |
| `./scripts/status.sh` | Shows every service port as UP or DOWN, plus the Rattle bootstrap state |
| `./scripts/test-all.sh` | Runs every test suite |
| `./scripts/proof-test.sh` | Runs `antt check` on the model and fails on any refused or open proof |
| `./scripts/unit-test.sh` | Runs the backend and frontend unit tests |
| `./scripts/integration-test.sh` | Runs the tests against the real AnTT: proofs, planted bugs, simulations |
| `./scripts/rattle-bootstrap.sh` | Builds the x86-64 image and starts the Rattle compiler bootstrap |
| `./scripts/rattle-check.sh` | Proves the Rattle crate with `bazel build` once the compiler exists |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops every service |

Ports are declared in `scripts/ports.env`: backend 8787, frontend 5191.
