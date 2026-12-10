---
name: verify
description: Build, run and drive the loan app (Spring Boot API + React UI + Postgres in podman) to verify a change at its real surface.
---

## Start and stop
* `./scripts/start-all.sh` starts postgres (podman), the backend jar and the Vite dev server, and prints the links. It builds the jar only if it is missing, so run `./scripts/build-backend.sh` after backend changes.
* Ports live in `scripts/ports.env`: backend 8481, frontend 5481, postgres 5457. Logs in `.run/logs/`.
* `./scripts/stop-all.sh` stops everything; `./scripts/status.sh` exits non-zero while anything is DOWN.

## Drive
* API: the REPL has no fetch. Write a small `.ts` file in the scratchpad and run it with `bun file.ts` (curl is blocked by a hook).
* UI: no Playwright in this project. Import it from a sibling POC: `pocs/dental-astra-6.2-poc/node_modules/playwright/index.mjs` in a `.mjs` script run with `node`. Use headless Chromium.
* Flows worth driving: apply with and without the co-borrower toggle, "See why" link, Review applications, then Review on an IN_REVIEW row with a short and then a valid reason, then Policy and terms switch to P2/T2 and back.

## Gotchas
* The versions page has a "Terms" select and a "Terms" table: use `getByRole("combobox", { name: "Terms" })`.
* Version switches persist in postgres. Always switch back to P1/T1 at the end.
* Integration tests write rows with email `ana@bank.test` into the same dev database.
* Schema changes need the dev volume dropped: `podman rm -f loan-app-postgres; podman volume rm cc-verify-poc_loan-app-data`.
