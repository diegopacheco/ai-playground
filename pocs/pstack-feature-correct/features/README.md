# Library verification map

This directory is the maintained source for verifying the user-facing behavior of the library app. It has one folder per feature. Each folder holds the feature map (`feature-map.md`, from the pstack create-verification-skill) and the correct artifacts (`correct.md`, from the pstack correct skill). Read this index before driving the app, then use the matching feature file as the recipe.

## Baseline preconditions

- Start everything with `./scripts/start-all.sh`. It starts Postgres on port 5447, the backend on 8471 and the UI on 5471.
- Run `./scripts/verify.sh doctor` and require `doctor ok`.
- Never drive a backend that `scripts/start-all.sh` did not start. The doctor refuses it.
- Every run uses a run id like `verify-20261208080046` inside ISBNs, titles and emails, so runs never collide.

## Driving conventions

- REST journeys run through `./scripts/verify.sh <feature>`. Each step prints PASS or FAIL.
- UI journeys run through Playwright MCP against `http://localhost:5471`. Use the form names, field labels, button names and table names listed in each feature file.
- Treat every command as literal.

## Proof and skip reporting

- `verify.sh` writes `artifacts/<feature>/evidence.json` with every request, the expected and real status, and the response body.
- A mutation is followed by a read-only second view (`GET` by id or list).
- Cleanup stops processes and never deletes `artifacts/`.
- Do not report a skipped entry point as verified through a different path.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph. It then has exactly four H2 sections in this order: `Sub-features`, `How to get to it (user POV)`, `Driving it with verify.sh and Playwright MCP`, `Gotchas`.

## Features

- [Books](./books/feature-map.md) covers adding, reading back and listing books, with ISBN validation. Correct: [books/correct.md](./books/correct.md).
- [Members](./members/feature-map.md) covers registering members with a unique email. Correct: [members/correct.md](./members/correct.md).
- [Loans](./loans/feature-map.md) covers lending, returning and the loan limits. Correct: [loans/correct.md](./loans/correct.md).
- [Platform](./platform/correct.md) has no user feature. It holds the correct artifacts that apply to every feature.
