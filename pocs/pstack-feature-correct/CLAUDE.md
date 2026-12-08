# Agent rules for pstack-feature-correct

Every contributor is an agent. Each rule below is enforced by something that fails. Run `./scripts/correct-test.sh` before saying a change is done.

## Rule table

| Rule | Level | Enforced by | Feature |
|---|---|---|---|
| Other features use `BookCatalog`, never `BookRepository` | architecture | package-private `BookRepository`, `ArchitectureTest` | books |
| Other features use `MemberDirectory`, never `MemberRepository` | architecture | package-private `MemberRepository`, `ArchitectureTest` | members |
| Loan rules live only in `LoanPolicy` | architecture | `LoanPolicy`, index `loans_one_active_per_book`, `LoanPolicyTest` | loans |
| ISBN is an `Isbn`, never a raw string | types | `Isbn` record, `IsbnTest` | books |
| Email is an `Email`, never a raw string | types | `Email` record, `EmailTest` | members |
| No `any` in TypeScript | types + lint | `tsconfig.json` strict, rule `no-any` | platform |
| Controllers call the feature service | lint | rule `controller-no-repository` | books |
| Time comes from the injected `Clock` | lint | rule `clock` | loans |
| No comments | lint | rule `no-comments` (Java and TS) | platform |
| Log only through `AppLogger` and `logger.ts` | lint | rules `no-system-out`, `logger-factory`, `no-console` | platform |
| Constructor injection only | lint | rule `field-injection` | platform |
| HTTP only through `src/shared/http.ts` | lint | rule `no-raw-fetch` | platform |

## When the operator corrects you

Use the pstack `/correct` skill installed in `.claude/skills/correct`. Fix the mistake, add the rule to this table, and add what enforces it in the same change. Add a past-mistake fixture that the new check fails on. If a rule here has nothing enforcing it, that is a repeat: fix it at the highest level now.

## Verifying a feature

Use the `verify-library` skill in `.claude/skills/verify-library`. The feature maps live in `features/<feature>/feature-map.md`.
