---
name: verify-library
description: Launch the pstack library app (Spring Boot API, React UI, Postgres), check it is the instance this run started, drive books, members and loans through the REST API with scripts/verify.sh or the UI with Playwright MCP, and keep the evidence. Use to prove a change to books, members or loans works for a user.
---

# Verify the library app

Generated with the pstack create-verification-skill. The feature map lives in `features/README.md` and `features/<feature>/feature-map.md` at the project root, one folder per feature.

## Launch

- `./scripts/setup.sh` once. It installs the pstack skills, pulls Postgres and installs dependencies.
- `./scripts/start-all.sh` starts Postgres (5447), the backend (8471) and the UI (5471). It waits until Postgres answers `pg_isready` and each port listens, then prints the links. The schema is created on backend start from `backend/src/main/resources/schema.sql`, so an empty database works.

## Doctor

- `./scripts/verify.sh doctor` is read-only. It checks Postgres is ready, the backend pid on 8471 is the one in `.run/backend.pid`, the API answers `GET /api/books` and echoes `X-Correlation-Id`, and the UI port listens. It refuses a backend that `start-all.sh` did not start.

## Drive

- REST: `./scripts/verify.sh books`, `./scripts/verify.sh members`, `./scripts/verify.sh loans` or `./scripts/verify.sh all`. Each step prints the method, path, expected and real status, and PASS or FAIL. The script exits 1 when any step fails.
- UI: Playwright MCP on `http://localhost:5471`. Forms are named `Add a book`, `Register a member`, `Lend a book`. Buttons are `Add book`, `Register member`, `Lend book`, `Return book`. Tables are named `Books`, `Members`, `Loans`. Errors show in an element with role `alert`.

## Evidence

- `artifacts/<feature>/evidence.json` holds every step: request, request body, expected status, real status, response body.
- Every mutation is followed by a read-only `GET` that shows the stored value.
- The real user path is used: no test-only endpoints, no mocks.
- UI proof is a Playwright MCP screenshot of the app viewport in `printscreens/`.

## Cleanup

- `./scripts/stop-all.sh` stops the UI and backend by the pids in `.run/` and stops the Postgres container. It never touches `artifacts/`.
- There is no delete API, so rows created by a run stay in Postgres. Every row carries the run id.

## Helpers

- `scripts/verify.sh [doctor|books|members|loans|all]`
- `scripts/status.sh` prints each port as UP or DOWN.
