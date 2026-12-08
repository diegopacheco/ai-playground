# pstack-feature-correct

A small library app (books, members, loans) built to show 2 skills from [pstack](https://github.com/cursor/plugins/tree/main/pstack) at work: **feature mapping** (from `create-verification-skill`) and **correct**. The backend is Java with Spring Boot, the frontend is TypeScript with React. The UI shows the feature map of every feature and what the correct skill produced for it.

## What is pstack

pstack is a set of agent skills written by poteto and published in the `cursor/plugins` repository. Each skill encodes one engineering habit, so an agent writes less code with higher quality. It runs in Cursor and in Claude Code. This POC uses 2 of its skills and installs them only inside this folder, in `.claude/skills/`, never globally.

## What is the feature map

The feature map comes from the pstack skill `create-verification-skill`. That skill generates a project-local verify skill that drives the real app the way a user does, plus a map with one file per user feature. Each feature file has exactly 4 sections:

- `Sub-features`: short ids, one line per behavior.
- `How to get to it (user POV)`: every entry point a user has.
- `Driving it with <harness>`: the exact commands and the observable result that proves each step.
- `Gotchas`: traps that waste or break a verification run.

Here the map lives in `features/<feature>/feature-map.md`, the generated verify skill is `.claude/skills/verify-library/SKILL.md`, and the harness is `scripts/verify.sh` plus Playwright MCP.

## What is correct

`correct` is the pstack skill that finds the mistakes agents keep repeating in a repo and makes each one impossible. It tries the highest level first:

1. Architecture: one owner per piece of state, hide internals so the wrong import fails.
2. Types: the bad state cannot be written.
3. Lint or CI check whose error names the fix.
4. Test the behavior.
5. Docs or agent rules last, only for judgment calls.

Each new check must be proven to fail on a real past mistake. The skill keeps a rule table in the agent instruction file that pairs each rule with what enforces it. Here that table is in `CLAUDE.md`, and the per-feature results are in `features/<feature>/correct.md`.

This repo is new and has no commit history to mine. The mistake classes were taken from the operator's agent instruction files (global CLAUDE.md, the java and ts stack rules). The past mistakes used as proof are the "Bad" samples from those rules.

## How it works

1. `scripts/install-pstack-skills.sh` downloads `correct` and `create-verification-skill` from `cursor/plugins`, pinned to one commit, into `.claude/skills/` of this folder.
2. Each feature has its own folder in 3 places: `backend/.../features/<feature>/`, `frontend/src/features/<feature>/` and `features/<feature>/` for the docs.
3. The feature map of each feature is written in `features/<feature>/feature-map.md`.
4. `scripts/verify.sh` drives every mapped REST step, checks status and body, and writes `artifacts/<feature>/evidence.json`.
5. The correct results are written in `features/<feature>/correct.md` and `CLAUDE.md`, and enforced by `ArchitectureTest`, `CorrectRulesTest` and the frontend `correct-lint`.
6. The UI reads the markdown, the evidence and `CLAUDE.md` at build time with `import.meta.glob` and shows them on the pstack pages.

## Architecture

![architecture](diagram/architecture.png)

## Folder per feature

| Feature | Backend | Frontend | Feature map | Correct |
|---|---|---|---|---|
| books | `backend/src/main/java/com/github/diegopacheco/pstack/features/books/` | `frontend/src/features/books/` | `features/books/feature-map.md` | `features/books/correct.md` |
| members | `backend/src/main/java/com/github/diegopacheco/pstack/features/members/` | `frontend/src/features/members/` | `features/members/feature-map.md` | `features/members/correct.md` |
| loans | `backend/src/main/java/com/github/diegopacheco/pstack/features/loans/` | `frontend/src/features/loans/` | `features/loans/feature-map.md` | `features/loans/correct.md` |
| platform | `backend/src/main/java/com/github/diegopacheco/pstack/platform/` | `frontend/src/shared/` | none, it is cross-cutting | `features/platform/correct.md` |
| pstack pages | none | `frontend/src/features/pstack/` | none | none |

## What correct generated per feature

| Feature | Class | Level | Artifact | Proof |
|---|---|---|---|---|
| books | B1 other features use `BookRepository` | architecture | package-private `BookRepository` and `Book`, public `BookCatalog` | `ArchitectureTest` compiles a probe and expects `BookRepository is not public` |
| books | B2 ISBN as raw string | types | `Isbn` record with check digit | `IsbnTest`, verify step `books-bad-check-digit` |
| books | B3 controller talks to the repository | lint | rule `controller-no-repository` | fixture `OrderController.java.txt` |
| members | M1 email as raw string | types | `Email` record, lowercased | `EmailTest`, verify step `members-duplicate-email` |
| members | M2 other features use `MemberRepository` | architecture | package-private `MemberRepository` | `ArchitectureTest` |
| loans | L1 loan rules copied around | architecture | `LoanPolicy` + sealed `LoanDecision`, index `loans_one_active_per_book` | `LoanPolicyTest`, `LibraryApiIT`, verify steps |
| loans | L2 `Instant.now()` for due dates | lint | rule `clock` | fixture `TokenService.java.txt` |
| platform | P1 comments | lint | rule `no-comments` (Java and TS) | fixture + TS case |
| platform | P2 logging outside the logger | lint | rules `no-system-out`, `logger-factory`, `no-console` | fixtures + TS case |
| platform | P3 field injection | lint | rule `field-injection` | fixture |
| platform | P4 raw `fetch` | lint | rule `no-raw-fetch` | TS case |
| platform | P5 `any` | types + lint | `strict` tsconfig, rule `no-any` | TS case |

## Features

- Books: add a book with a validated ISBN-13, list and read it back. Stops phantom books from typos.
- Members: register a member with a unique, lowercased email. Stops the same person being 2 members.
- Loans: lend for 14 days, return, at most 3 active loans per member, 1 active loan per book. The rule a library needs most.
- pstack overview: explains pstack, feature map and correct, lists every feature folder with counts, and shows the `CLAUDE.md` rule table.
- Feature page with 3 tabs: Feature map, Correct, Evidence. Shows the docs and the last verify run per feature.

## Stack

- Java 25 (compiled with `--release 25`), Maven, Spring Boot 4.2.0: the backend.
- Spring Data JDBC and HikariCP: plain repositories without an ORM.
- Postgres 17 in podman: the database, with a partial unique index for the loan race.
- TypeScript 7, Bun 1.4, Vite 8, React 19.3: the frontend.
- TanStack Router (file routes), Query (server state), Form (forms), Table v9 (tables).
- No markdown library: `frontend/src/features/pstack/markdown.ts` parses the 5 block kinds the docs use.

## API

Base URL `http://localhost:8471/api`. Errors are `ProblemDetail` JSON with `status` and `detail`. Every response echoes `X-Correlation-Id`.

| Method | Path | Body | Success | Errors |
|---|---|---|---|---|
| POST | `/books` | `{"isbn","title","author"}` | 201 book | 400 bad ISBN or blank field, 409 ISBN exists |
| GET | `/books` | | 200 list | |
| GET | `/books/{id}` | | 200 book | 404 |
| POST | `/members` | `{"name","email"}` | 201 member | 400 bad email, 409 email exists |
| GET | `/members` | | 200 list | |
| GET | `/members/{id}` | | 200 member | 404 |
| POST | `/loans` | `{"bookId","memberId"}` | 201 loan | 404 unknown book or member, 409 book on loan or 3 active loans |
| POST | `/loans/{id}/return` | | 200 loan | 404, 409 already returned |
| GET | `/loans` | | 200 list | |

## Design decisions

- Repositories and entities are package-private. Each feature exposes 1 public service, so a cross-feature shortcut does not compile.
- `Isbn` and `Email` validate in their constructors. Inside the domain the value is always valid.
- `LoanPolicy` is a pure function returning a sealed `LoanDecision`. The database index backs it for 2 requests at the same moment.
- The correct checks are plain JUnit and Bun tests with no lint library. Each rule has a past-mistake fixture, and a test fails if a rule has none.
- The UI reads the docs at build time, so the docs in `features/` are the single source. There is no backend endpoint for them.
- The pstack skills are downloaded by a script and git-ignored. The pstack folder in `cursor/plugins` has no LICENSE file, so this repo does not copy them.

## How to run

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/verify.sh all
./scripts/test-all.sh
./scripts/ui.sh
./scripts/stop-all.sh
```

To use the pstack skills from Claude Code, open Claude Code in this folder and type `/correct` or `/create-verification-skill`.

## Printscreens

### pstack overview
What pstack, feature map and correct are, one card per feature folder with its sub-feature and mistake-class counts, and the rule table from `CLAUDE.md`.

![overview](printscreens/01-pstack-overview.png)

### Books: feature map
The 7 sub-features as chips, the user entry points, the exact verify steps and the gotchas, read from `features/books/feature-map.md`.

![books feature map](printscreens/02-books-feature-map.png)

### Books: correct
The 3 mistake classes as cards with the level badge (architecture, types, lint), evidence, artifact and proof, plus why a higher level did not work.

![books correct](printscreens/03-books-correct.png)

### Books: evidence
The last `verify.sh books` run: every request, expected and real status, and the response body.

![books evidence](printscreens/04-books-evidence.png)

### Loans: correct
The loan rules owned by `LoanPolicy` and the clock lint.

![loans correct](printscreens/05-loans-correct.png)

### Platform: correct
The 5 cross-cutting classes, the generated-file exception and the artifacts.

![platform correct](printscreens/06-platform-correct.png)

### Books
A book added through the `Add a book` form shows in the `Books` table.

![books](printscreens/07-books.png)

### Members
A member registered through the `Register a member` form.

![members](printscreens/08-members.png)

### Loans
Effective Java is lent to Grace Hopper. Lending it again shows `book is already on loan` from the backend.

![loans](printscreens/09-loans.png)

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs the pstack skills, pulls Postgres, resolves Maven and Bun dependencies |
| `./scripts/install-pstack-skills.sh` | Downloads `correct` and `create-verification-skill` into `.claude/skills/` |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Builds the backend jar |
| `./scripts/build-frontend.sh` | Typechecks and builds the frontend |
| `./scripts/start-all.sh` | Starts every service and prints the full link of each one |
| `./scripts/status.sh` | Shows every service port as UP or DOWN |
| `./scripts/verify.sh` | Runs the verify skill harness: `doctor`, `books`, `members`, `loans` or `all` |
| `./scripts/test-all.sh` | Runs every test suite |
| `./scripts/unit-test.sh` | Runs the backend and frontend unit tests |
| `./scripts/correct-test.sh` | Runs the correct checks and their past-mistake proofs |
| `./scripts/integration-test.sh` | Runs the backend integration tests against Postgres |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops every service |
| `./scripts/sql-console.sh` | Opens psql on the database |

Ports are declared in `scripts/ports.env`: backend 8471, frontend 5471, postgres 5447.
