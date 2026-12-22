<p align="center"><img src="frontend/public/logo.svg" alt="Ontology Gate logo" width="110" /></p>

# Ontology Gate

A gate between an agent and a shop. The agent proposes an action, such as a refund. The gate checks it against an ontology and only then lets it change anything. The same proposal on the same shop always gets the same answer, and a blocked action names the rule it broke.

There is no LLM in this project. The proposals come from the UI, the API or the scenario file, and stand in for what an agent would send.

## Inspired by

[Why Agentic Systems Need Ontologies](https://mdflow.cz/blog/why-agentic-systems-need-ontologies), from the MDflow blog. The article says a well typed call can still break a business rule, and names three cases: a second refund on the same order, a payout sent to a support representative instead of the buyer, and an order status of `probably shipped`. All three are scenarios here.

| Idea | Where it is in this project |
|---|---|
| Type safety is not business safety | `probably shipped` passes the type check and is blocked by the rule `known-status` |
| Validate before execution | The shop changes only after every rule passes |
| Shared vocabulary | Orders, invoices, statuses and actions use schema.org. Agents, people and activities use W3C PROV-O |
| Inference and validation are different | OWL derives that an order is paid. SHACL decides if the refund may run |
| People review ontology changes | An agent cannot raise its own refund limit, not even by approving itself |
| Ontologies as executable specifications | 14 rules run on every proposal they target, and 8 lint checks run on the ontology itself |

## How it works

1. The UI sends a proposal as JSON.
2. The type check refuses malformed input with a 400. The ontology is not reached.
3. The proposal becomes RDF facts, next to the facts of the shop.
4. OWL RL inference adds facts nobody stated. An invoice with `PaymentComplete` makes its order a `shop:PaidOrder`. A refund is also a `schema:TradeAction`, so the price rule reaches it.
5. SHACL checks every rule that targets the proposal.
6. If all rules pass and the caller asked to run it, the shop changes. If one fails, nothing changes.
7. If no rule targets a proposal, that is an error and never an approval.

## Architecture

![Architecture: UI, type check, OWL inference, SHACL rules, shop state and ontology lint](docs/architecture.png)

## Features

- **Action check**: refund an order, change its status, or change the refund limit. Check only, or check and run.
- **Named answers**: each rule shows pass or broken, the message, and the value that broke it, so the next try can fix it.
- **Inferred facts**: the UI lists what OWL derived, so the answer can be followed.
- **Ontology view**: class graph, order lifecycle, properties, and the SHACL source of each rule.
- **Scenarios**: 19 known good and bad actions with their expected answers.
- **Ontology lint**: 8 checks, listed below, in the UI and on the command line.

## Ontologies

| File | What it is |
|---|---|
| `ontology/vendor/schemaorg.ttl` | The published schema.org vocabulary, unchanged |
| `ontology/vendor/prov-o.ttl` | The published W3C PROV-O ontology, unchanged |
| `ontology/shop.ttl` | 8 classes and 6 properties of the shop, anchored to the two above |
| `ontology/rules.ttl` | 14 SHACL rules |
| `ontology/orders.ttl` | The starting orders, agents and people |
| `ontology/scenarios.json` | 19 proposals with the rules each one must break |

### Rules

| Rule | Applies to | Blocks when |
|---|---|---|
| `known-proposer` | `shop:GovernedAction` | The proposer must be one registered software agent or person. |
| `known-order` | `shop:OrderAction` | The action must point at one existing order. |
| `positive-price` | `schema:TradeAction` | A trade action must carry one price above zero. |
| `same-currency` | `shop:RefundAction` | The refund currency must be the invoice currency. |
| `order-is-paid` | `shop:RefundAction` | The order was never paid, so there is nothing to refund. |
| `refund-once` | `shop:RefundAction` | This order already has a completed refund. |
| `within-total` | `shop:RefundAction` | The refund is larger than the invoice total. |
| `refund-to-customer` | `shop:RefundAction` | The refund recipient is not the customer of the order. |
| `large-refund-approved` | `shop:RefundAction` | A refund above the limit needs approval from a person other than the proposer. |
| `known-status` | `shop:StatusChangeAction` | The target status is not a schema.org OrderStatus. |
| `allowed-transition` | `shop:StatusChangeAction` | The order cannot move from its current status to the target status. |
| `paid-before-work` | `shop:StatusChangeAction` | The order must be paid before it is processed or shipped. |
| `limit-change-approved` | `shop:LimitChangeAction` | Changing a constraint needs approval from a person other than the proposer. |
| `limit-not-negative` | `shop:LimitChangeAction` | The new refund limit must be one amount of zero or more. |

### Lint checks

| Check | What it proves |
|---|---|
| `terms-exist` | Every schema.org, PROV-O and shop term in use is defined, so a typo cannot disable a rule |
| `terms-documented` | Every shop term has a label and a comment |
| `classes-anchored` | Every shop class descends from schema.org or PROV-O |
| `rules-complete` | Every rule has a label, message, severity and target |
| `rules-well-formed` | The rules are valid SHACL |
| `checks-not-vacuous` | Inference never makes a class check pass by itself |
| `domains-respected` | Order data uses each property on the right class |
| `orders-consistent` | Actions already recorded in the order data break no rule |

A check that looked at 0 items fails.

## Stack

- **Python 3.15, uv, Granian**: backend language, package manager and server.
- **rdflib**: reads Turtle files and holds the graph.
- **owlrl**: OWL RL inference.
- **pySHACL**: SHACL validation.
- **TypeScript 7, React 19, Vite, Bun**: the UI and its tools.
- **TanStack Router, Query, Form, Table**: routes, server state, the proposal form and the tables.
- **ruff, ty, oxlint**: lint and types, with a complexity gate of 15.
- **pytest, Hypothesis, Vitest, Playwright**: tests.

## API

| Method and path | What it does |
|---|---|
| `POST /api/actions/verify` | Checks a proposal and changes nothing |
| `POST /api/actions/execute` | Checks a proposal and applies it when allowed |
| `GET /api/shop` | Orders and the refund limit |
| `GET /api/decisions` | The last 50 decisions, newest first |
| `POST /api/reset` | Restores the starting shop and clears the decisions |
| `GET /api/ontology` | Classes, properties, lifecycle and rules |
| `GET /api/lint` | Runs the lint checks |
| `GET /api/scenarios` | Lists the scenarios |
| `POST /api/scenarios/run` | Runs every scenario on the starting shop |
| `GET /api/health` | Says the server is up |

A blocked action is a 200 with `"allowed": false`. A malformed one is a 400 with an `error` text.

```bash
curl -X POST http://localhost:8421/api/actions/verify -d '{
  "kind": "refund", "proposer": "refund-agent", "approver": null,
  "order": "O-1002", "amount": "80.00", "currency": "USD", "recipient": "bruno"
}'
```

## Design decisions

- **Money is text on the wire and `Decimal` in Python.** No float ever touches an amount.
- **No `rdfs:range` on `shop:approvedBy`.** In OWL a range is a source of new facts. With a range of `prov:Person`, any made up approver would be inferred to be a person and pass. A test proves it, and `checks-not-vacuous` guards it.
- **The whole graph is validated, then filtered to the proposal.** The `focus_nodes` option of pySHACL also filters shapes nested in `sh:or`, and an unregistered agent got through.
- **Only the needed part of schema.org is reasoned over.** The loader takes the terms in use and their ancestors, which keeps one check at about 0.2 seconds.
- **Every rule has a scenario only it blocks.** A test removes each rule and expects its scenarios to pass.

## Limits

- The approver is a name in the request. There is no login, so nothing proves Dana approved.
- The shop lives in memory of one process. A restart resets it.
- One proposal is checked at a time.

## Run it

You need `uv` and `bun`. Coverage also needs `jq`.

```bash
./scripts/setup.sh
./scripts/start-all.sh
./scripts/ui.sh
```

## Tests

```bash
./scripts/test-all.sh
```

- **Unit**: each scenario, each rule removed, each lint check broken on purpose, a property test on refund amounts and approvers, and the UI logic.
- **Integration**: real HTTP calls to a real server process.
- **End to end**: the journeys in a headless browser, and each tab at phone width.

## Printscreens

### Check an action: allowed

A full refund of a paid order. All 9 rules pass, the order shows the refund, and the decision is logged.

![An allowed refund with 9 passing rules](printscreens/action-allowed.png)

### Check an action: blocked

The status `probably shipped` is a valid text, so the type check passes. The ontology blocks it and nothing changes.

![A blocked status change naming the broken rule](printscreens/action-blocked.png)

### Ontology

The classes with schema.org in blue, PROV-O in purple and the shop in amber. Dashed boxes are inferred. Below are the rules of the chosen class, the order lifecycle, every rule and every property.

![The ontology tab with the class graph](printscreens/ontology.png)

### Scenarios

Each scenario runs on a fresh shop. The table compares the expected answer with the answer of the gate.

![19 of 19 scenarios match](printscreens/scenarios.png)

### Lint

The 8 checks on the ontology, with how many items each one looked at.

![8 of 8 lint checks pass](printscreens/lint.png)

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs dependencies and prepares the app |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-backend.sh` | Builds the backend |
| `./scripts/build-frontend.sh` | Builds the frontend |
| `./scripts/cli.sh lint` | Lints the ontology |
| `./scripts/cli.sh scenarios` | Runs every scenario |
| `./scripts/start-all.sh` | Starts every service and prints the full link of each one |
| `./scripts/status.sh` | Shows every service port as UP or DOWN |
| `./scripts/lint.sh` | Lints the ontology, the backend and the frontend |
| `./scripts/test-all.sh` | Runs lint, scenarios and every test suite |
| `./scripts/unit-test.sh` | Runs the unit tests |
| `./scripts/integration-test.sh` | Runs the integration tests |
| `./scripts/e2e-test.sh` | Runs the browser tests, starting the app when it is down |
| `./scripts/coverage-test.sh` | Fails under 80% lines or 70% branches |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops every service |

Ports are declared in `scripts/ports.env`.
