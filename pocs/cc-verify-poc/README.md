# Loan application app

A loan application app. A person applies and gets an answer right away. The decision comes from a repayment score, income after state tax, an optional co-borrower and versioned rules. Admins see why each application got its decision, review borderline cases with a required reason, and switch the policy and terms versions from the UI.

## How it works

1. The person fills in name, email, state, yearly income, amount, term, credit score, other monthly debts and years at the current job. A co-borrower (name and income) is optional, behind a toggle.
2. The form limits come from the active terms version (`GET /api/versions`), so the UI and the API refuse the same input.
3. `POST /api/applications` validates the input in records (`Applicant`, `LoanTerms`, `Household`, `CreditProfile`, `CoBorrower`) and keeps money in cents.
4. `LoanPolicy` works out the monthly payment at the active terms rate. It then works out household income after the state income tax (`StateTaxes`).
5. `Scorecard` gives a 0 to 100 repayment score from 5 factors. Each factor keeps its points and a plain-text reason.
6. If the payment is over the active policy's limit of income after tax, the loan is denied whatever the score. Otherwise the score bands approve, send to review, or deny.
7. The application is saved with its score, factors, numbers, and the policy and terms versions used.
8. A reviewer opens `/review/$id`, reads why, writes a reason of at least 10 characters, and approves or rejects once. A second or parallel review returns `409`.
9. An admin switches the active policy and terms on `/policy`. New applications use the new versions. Old ones keep theirs.

## Architecture

![Architecture](diagram/architecture.png)

## Features

* State income tax: the decision uses what the household keeps after tax, so the same loan can be fine in Texas and denied in Oregon.
* Co-borrower income: a second earner can turn a denial into an approval, and adds 5 score points.
* Repayment score from 0 to 100 (credit score 40, debt to income 30, job stability 15, loan term 10, co-borrower 5): one number that tells whether the person will pay back.
* Hard payment limit: a loan that takes too much of income after tax is denied even with a perfect score.
* Why page for admins: the decision rule, who decided, where the score lost points, each factor and every number behind it.
* Reason required to approve or reject: every human decision is saved with its reason.
* Versioned policy (P1, P2) and terms (T1, T2): switch in one click, with no restart. Each application records the versions that decided it.
* One review only, even under concurrency: optimistic locking (`row_version`) turns a parallel second review into `409`.
* Correlation id: every request carries `X-Correlation-Id` from the browser to the backend logs.

## Stack

* Java 25: records, sealed interfaces and pattern matching keep the decision code small.
* Spring Boot 4.2 with virtual threads: plain blocking code that still scales.
* Spring Data JDBC: one aggregate (application plus its factors), with optimistic locking through `@Version`.
* Postgres 17 in podman: real database for the app and the integration tests.
* TypeScript 7, Bun 1.4, Vite 8, React 19.3: fast build and test with one tool.
* TanStack Router, Query, Form, Table: typed routes, server state, form validation and tables.

## Versions

| Version | Kind | Rules |
|---|---|---|
| T1 | terms | 9% a year, $1,000 to $100,000, 6 to 60 months |
| T2 | terms | 7.5% a year, $1,000 to $150,000, 6 to 72 months |
| P1 | policy | payment up to 45% of income after tax, approve from score 70, review from 50 |
| P2 | policy | payment up to 40% of income after tax, approve from score 75, review from 60 |

Versions are defined in `VersionCatalog`. A new version is a new entry there, with its own tests. The active pair lives in the `active_versions` table and changes through `PUT /api/versions/active` or the Policy and terms page.

State income tax rates in `StateTaxes` are one simplified flat rate per state (51 entries, 9 at 0%). They are not real tax brackets.

## Contracts / APIs

| Method | Path | What it does | Errors |
|---|---|---|---|
| `POST` | `/api/applications` | Submits an application and returns the decision | `400` bad input or wrong JSON type, `409` the rules changed since the form loaded |
| `GET` | `/api/applications` | Lists every application, newest first | |
| `GET` | `/api/applications/{id}` | Returns one application with its factors | `400` id not a whole number, `404` |
| `POST` | `/api/applications/{id}/approve` | Reviewer approves, body `{"reason": "..."}` | `400` no reason, `404`, `409` not in review or changed at the same time |
| `POST` | `/api/applications/{id}/reject` | Reviewer rejects, body `{"reason": "..."}` | same as approve |
| `GET` | `/api/versions` | Active versions and the full catalog | |
| `PUT` | `/api/versions/active` | Switches versions, body `{"policyVersion":"P2","termsVersion":"T2"}` | `400` unknown version |
| `GET` | `/api/states` | States with their income tax rate | |

Request:

```json
{
  "applicantName": "Ana Silva", "email": "ana@mail.com", "state": "CA", "annualIncome": 48000,
  "amount": 18000, "termMonths": 36, "creditScore": 735, "monthlyDebts": 400, "yearsEmployed": 4,
  "coBorrower": { "name": "Marco Rossi", "annualIncome": 36000 },
  "policyVersion": "P1", "termsVersion": "T1"
}
```

Response (shortened):

```json
{
  "id": 29, "state": "CA", "stateTaxPercent": 6.00, "policyVersion": "P1", "termsVersion": "T1",
  "monthlyPayment": 572.40, "netMonthlyIncome": 6580.00, "paymentSharePercent": 8.7, "debtToIncomePercent": 14.8,
  "score": 81, "status": "APPROVED", "reason": "repayment score 81 of 100 is 70 or more (policy P1)",
  "decidedBy": "policy", "reviewNote": null,
  "factors": [ { "name": "Credit score", "points": 31, "maxPoints": 40, "detail": "credit score 735 on a 300 to 850 scale" } ]
}
```

Errors use `ProblemDetail`: `{ "status": 400, "detail": "amount must be between 1000 and 100000 under terms T1" }`.

Input rules the API enforces on every request:

* `policyVersion` and `termsVersion` are the versions the form showed. If they are not the active ones the API answers `409` and stores nothing, so a form left open across a switch is never decided under rules the user did not see.
* JSON types are strict: `700.5` for a whole number, `"10000"` for an amount or a number for a text field is `400` with the field name, never converted.
* Every value has a limit that fits its database column: names up to 120 characters, email up to 200, yearly income 1,200 to 10,000,000, co-borrower income up to 10,000,000, monthly debts up to 100,000. Oversized input is `400`, never a `500`.

## Key data structures and design decisions

* `Decision` is a sealed interface (`Approved`, `NeedsReview`, `Declined`) that carries an `Assessment`: payment, net income, shares, score and factors. The switch that maps it to `Status` fails to compile if a case is missing.
* `LoanPolicy.judge(assessment, policy)` is separate from `assess(case)`, so the bands and the hard limit can be tested with any score.
* Versions are code, not data: each one is reviewed and tested, and an unknown id is refused instead of falling back to a default.
* Applications store their version ids and the full explanation, so a decision can be explained later even after the active versions change.
* Money is `BigDecimal` with exactly 2 decimals (`Money.cents`). More decimals are refused, so a reloaded application matches the one returned at submit.
* `LoanApplication.reviewed` is the only way to change a status. It keeps the policy reason and adds the reviewer's reason.
* Review mutations are not optimistic in the UI. A loan decision is money, so the UI waits for the server.
* Property tests use a small seeded generator written in the project (`Property.forAll` in Java, `forAll` in TypeScript), no extra library. A failure prints the seed, the try number and the input, and `-Dproperty.seed` or `PROPERTY_SEED` replays it.
* The schema-fit property reads the column sizes from `schema.sql` itself, so a column shrunk later without a matching limit fails the build.

## How to run

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/test-all.sh
./scripts/stop-all.sh
```

Tests:

* Backend unit (JUnit, 54 tests):
  * payment math checked against an independent amortization schedule for 72 amount, term and rate combinations
  * every score band edge
  * hard limit at 45.0% and 45.1%
  * P1 and P2 split on the same cases
  * T1 and T2 limits and rates
  * a state flipping the decision
  * a co-borrower flipping the decision
  * debts moving one loan from approved to review to denied
  * money in cents
  * all 51 states
  * broken versions refused
  * property: 20,000 random and extreme requests per run are either refused with a readable error or fit every column of `schema.sql` (no overflow, no divide by zero)
  * property: every accepted request is decided exactly by its policy bands and hard limit, a co-borrower never worsens a decision, a higher state tax never improves one
  * property: any wrong JSON type is refused, never converted
  * property: a submit is decided only under the exact versions the form showed
  * property: money keeps exact cents or is refused
* Backend integration (JUnit plus Postgres, 12 tests):
  * 8 parallel approve and reject clicks where exactly one wins
  * a version switch that changes new decisions but not old ones
  * a required review reason
  * 19 kinds of bad input, including oversized values and wrong JSON types
  * a stale form answered with `409` and no row stored
  * property: 400 random payloads never get a `5xx`, every refusal has a `detail`, and every `201` reloads identically
  * property: random path ids and review bodies never get a `5xx`
  * factors reloaded in order
  * correlation id
* Frontend unit (bun test, 33 tests):
  * form limits follow the terms version
  * cents and whole-number rules
  * a hidden co-borrower is never sent
  * review reason length
  * a payload whose score does not add up is refused
  * points-lost ordering
  * the hard limit judged with the application's own policy
  * property: any id in a review URL is a positive whole number or a readable error, never `#NaN`
  * property: an error shown to the user is never a raw response body
  * property: anything the form accepts is inside the backend limits
  * property: the payload always carries the versions the form showed

Each bug found by `/verify` was put back on purpose to check that these properties catch it. All 9 were caught: oversized income, oversized name, tiny income that divided by zero, a skipped version check, loose JSON, `Number("abc")` ids, raw JSON errors, a payload ignoring the shown versions, and a form income cap above the backend's.

## Printscreens

### Apply page

![Apply](printscreens/1-apply-empty.png)

The form under terms T1 and policy P1. The hint below the form shows the active rules.

### Validation before submit

![Validation](printscreens/2-apply-validation.png)

$150,000 is over the T1 limit, 900 is not a credit score, and the co-borrower needs a name. The UI refuses these with the same limits as the API.

### Instant decision

![Decision](printscreens/3-apply-decision.png)

Sofia in California with co-borrower Marco. Score 81, approved at once by policy P1.

### All applications

![Applications](printscreens/4-applications.png)

Every application with state, payment share, score, status and the versions that decided it. Rows in review have a Review button. The others have Why.

### Why page for a case in review

![In review](printscreens/5-why-in-review.png)

John Park scored 59, so a reviewer decides. The page lists where the score lost points, every factor, and the numbers. The reviewer typed "ok", which is refused because a reason needs at least 10 characters.

### After a reviewer approves

![After review](printscreens/6-why-after-review.png)

Ravi Patel was approved by a reviewer. The reviewer's reason is saved next to the original policy explanation.

### Denied by the hard limit

![Hard limit](printscreens/7-why-hard-limit.png)

Lee Chen has a credit score of 810, but after Oregon's 8.75% tax the payment takes 66.8% of income. P1 never lends above 45%, so the score of 62 did not count.

### Policy and terms

![Policy and terms](printscreens/8-policy-and-terms.png)

The active versions and the full catalog.

### After switching to P2 and T2

![Switched](printscreens/9-policy-switched.png)

The admin switched to the strict policy and the lower-rate terms. No restart is needed.

### Apply page under P2 and T2

![Apply under P2 T2](printscreens/10-apply-under-p2-t2.png)

The form hint and limits follow the new versions at once: 7.5% a year, up to $150,000 and 72 months, approve from 75.

### Rules changed while the form was open

![Rules changed](printscreens/11-rules-changed-while-form-open.png)

The form was filled under P1 and T1, then the versions were switched to P2 and T2 before submit. The API answered `409` and stored nothing. The page says why, keeps what was typed and refreshes the hint to T2 and P2, so the next submit is decided under the rules on screen.

### Bad application id

![Bad id](printscreens/12-bad-application-id.png)

`/review/abc` is refused by the route itself, with a plain message instead of "Application #NaN" and a raw server error.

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
