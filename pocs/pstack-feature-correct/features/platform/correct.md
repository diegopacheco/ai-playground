# Platform: correct

Mistake classes that cut across every feature. Evidence comes from the operator's global CLAUDE.md and the java and ts stack rules. I did not verify incident counts.

## Mistake classes

| ID | Mistake class | Evidence | Level | Artifact | Proof |
|---|---|---|---|---|---|
| P1 | Comments in code | Global CLAUDE.md "Never use comments" | lint | Rule `no-comments` in backend `SourceRules.java` and frontend `scripts/correct-rules.ts` | Fixture `past-mistakes/no-comments/OrderService.java.txt` and the `no-comments` case in `correct-rules.test.ts` |
| P2 | Logging with `System.out`, `LoggerFactory` or `console.log` instead of the one logger | Java stack Bad sample 5, ts stack Bad sample 10 | lint | Rules `no-system-out`, `logger-factory` (allowed only in `AppLogger.java`) and `no-console` (allowed only in `src/shared/logger.ts`) | Fixtures `past-mistakes/no-system-out`, `past-mistakes/logger-factory`, and the `no-console` case |
| P3 | Field injection with `@Autowired` | Java stack Bad sample 2 | lint | Rule `field-injection`, error says use constructor injection | Fixture `past-mistakes/field-injection/OrderService.java.txt` |
| P4 | Raw `fetch` in components or hooks | ts stack Bad samples 4 and 5 | lint | Rule `no-raw-fetch` (allowed only in `src/shared/http.ts`) | The `no-raw-fetch` case in `correct-rules.test.ts` uses the `useEffect` plus `fetch` past mistake |
| P5 | `any` types | ts stack Bad sample 1 | types | `strict` and `noUncheckedIndexedAccess` in `tsconfig.json` stop implicit `any`. Rule `no-any` stops the explicit one | The `no-any` case in `correct-rules.test.ts` |

## Why a higher level did not work

- P1, P2, P3: the Java compiler accepts comments, `System.out` and `@Autowired`, and none of them can be hidden by package rules.
- P4: `fetch` is a browser global. It cannot be removed from the type scope without breaking `http.ts`.
- P5: `strict` catches implicit `any` but still compiles `items: any`, so the explicit case needs the lint.

## Exceptions

- `frontend/src/routeTree.gen.ts` is skipped by the frontend lint. TanStack Router generates it with comments. Listed in `GENERATED` in `frontend/scripts/correct-rules.ts`. No expiry: it goes away only if the router stops generating comments.

## Artifacts

- `backend/src/test/java/com/github/diegopacheco/pstack/correct/SourceRules.java`
- `backend/src/test/java/com/github/diegopacheco/pstack/correct/CorrectRulesTest.java`
- `backend/src/test/resources/correct/past-mistakes/` (one folder per rule)
- `frontend/scripts/correct-rules.ts`, `frontend/scripts/correct-lint.ts`, `frontend/scripts/correct-rules.test.ts`
- `scripts/correct-test.sh` runs all of them
