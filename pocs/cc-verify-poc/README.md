# Loan application app

A simple loan application app. A person applies for a loan and gets an answer right away. Borderline cases go to a reviewer, who approves or rejects them once.

## How it works

1. The person fills in name, email, yearly income, amount ($1,000 to $100,000) and term (6 to 60 months) on the Apply page.
2. The UI checks the fields with the same limits as the backend and posts to `POST /api/applications`.
3. `Applicant` and `LoanTerms` validate the input. Bad input returns `400` with a `ProblemDetail`.
4. `LoanPolicy` computes the monthly payment with the amortization formula at 9% a year, rounded to cents with `BigDecimal`.
5. It divides the payment by monthly income. Up to 30% is `APPROVED`, 30% to 45% is `IN_REVIEW`, over 45% is `REJECTED`.
6. The application is saved in Postgres and the decision with its reason is shown to the person.
7. On the Review applications page, a reviewer approves or rejects `IN_REVIEW` applications. A second review returns `409`.

## Architecture

![Architecture](diagram/architecture.png)

## Features

* Instant decision: the person sees approved, in review or rejected with the payment and the reason on submit.
* Monthly payment at 9% a year: the person sees what they will really pay before they commit.
* Human review band: cases between 30% and 45% of income are not auto declined, a person looks at them.
* One review only: an application decided by a reviewer or by the policy cannot be flipped later.
* Same limits in UI and API: the user sees the error before a round trip, and the API still refuses bad input.
* Correlation id: every request carries `X-Correlation-Id` from the browser to the backend logs.

## Stack

* Java 25: records, sealed interfaces and pattern matching keep the decision code small.
* Spring Boot 4.2 with virtual threads: plain blocking code that still scales.
* Spring Data JDBC: one repository, no ORM magic.
* Postgres 17 in podman: real database for the app and the integration tests.
* TypeScript 7, Bun 1.4, Vite 8, React 19.3: fast build and test with one tool.
* TanStack Router, Query, Form, Table: typed routes, server state, form validation and the review table.

## Contracts / APIs

| Method | Path | What it does | Errors |
|---|---|---|---|
| `POST` | `/api/applications` | Submits an application and returns the decision | `400` bad input |
| `GET` | `/api/applications` | Lists every application, newest first | |
| `GET` | `/api/applications/{id}` | Returns one application | `404` |
| `POST` | `/api/applications/{id}/approve` | Reviewer approves an `IN_REVIEW` application | `404`, `409` not in review |
| `POST` | `/api/applications/{id}/reject` | Reviewer rejects an `IN_REVIEW` application | `404`, `409` not in review |

Request:

```json
{ "applicantName": "Ana Silva", "email": "ana@mail.com", "annualIncome": 60000, "amount": 10000, "termMonths": 36 }
```

Response:

```json
{
  "id": 1, "applicantName": "Ana Silva", "email": "ana@mail.com", "annualIncome": 60000, "amount": 10000,
  "termMonths": 36, "monthlyPayment": 318.00, "status": "APPROVED",
  "reason": "payment is 6.4% of monthly income, at or under 30%",
  "createdAt": "2026-12-09T10:00:00Z", "decidedAt": "2026-12-09T10:00:00Z"
}
```

Errors use `ProblemDetail`: `{ "status": 400, "detail": "amount must be between 1000 and 100000" }`.

## Key data structures and design decisions

* `Decision` is a sealed interface with `Approved`, `NeedsReview` and `Declined`. The `switch` that maps it to `Status` fails to compile if a case is missing.
* `LoanTerms` and `Applicant` are records that validate in the constructor, so the policy only sees valid values.
* `LoanApplication.reviewed` is the only way to change a status, and it refuses anything that is not `IN_REVIEW`.
* Money is `BigDecimal` in Java and `numeric(14,2)` in Postgres. Payments round half even to cents.
* The clock is injected, so tests control `createdAt` and `decidedAt`.
* Review mutations are not optimistic. A loan decision is money, so the UI waits for the server.

## How to run

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/test-all.sh
./scripts/stop-all.sh
```

Tests:

* Backend unit (JUnit, 14 tests): payment math, the 30% and 45% limits, input limits, status changes.
* Frontend unit (bun test, 8 tests): form rules match the API limits, API payload parsing.
* Backend integration (JUnit plus Postgres, 5 tests): the full HTTP flow for approve, review, decline, bad input and correlation id.

## Printscreens

### Apply page

![Apply page](printscreens/1-apply-empty.png)

The form a person sees first. The hint below the form explains the three bands.

### Validation before submit

![Validation](printscreens/2-apply-validation.png)

An income of 0 and an amount of 500 are refused in the browser with the same limits the API uses.

### Instant decision

![Decision](printscreens/3-apply-decision.png)

A $12,000 loan for 24 months on a $72,000 income. The payment is $548.22, 9.1% of monthly income, so it is approved at once.

### Review applications

![Review](printscreens/4-applications-review.png)

Every application, newest first. Ravi Patel is in review at 38.2% of income, so only that row has Approve and Reject buttons.

### After the reviewer approves

![After approve](printscreens/5-applications-after-approve.png)

The reviewer approved Ravi Patel. The row now says "approved by a reviewer" and has no review buttons, because a decision can only be made once.

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs dependencies and prepares the app |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Builds the backend |
| `./scripts/build-frontend.sh` | Builds the frontend |
| `./scripts/start-all.sh` | Starts every service and prints the full link of each one |
| `./scripts/status.sh` | Shows every service port as UP or DOWN |
| `./scripts/test-all.sh` | Runs every test suite |
| `./scripts/unit-test.sh` | Runs the backend and frontend unit tests |
| `./scripts/integration-test.sh` | Runs the backend integration tests against Postgres |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops every service |
| `./scripts/sql-console.sh` | Opens a console on the database |

Ports are declared in `scripts/ports.env`: backend 8481, frontend 5481, postgres 5457.

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/status.sh
./scripts/ui.sh
./scripts/stop-all.sh
```
