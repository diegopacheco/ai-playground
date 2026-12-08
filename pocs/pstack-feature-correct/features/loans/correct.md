# Loans: correct

Mistake classes for the loans feature. Same evidence source: the operator's instruction files. I did not verify incident counts.

## Mistake classes

| ID | Mistake class | Evidence | Level | Artifact | Proof |
|---|---|---|---|---|---|
| L1 | Loan rules (3 book limit, one active loan per book) copied into the controller or the UI and drifting apart | Stack rules "services hold the rules" and "DRY: one piece of knowledge lives in one place" | architecture | `LoanPolicy` is the one owner of the rules and returns a sealed `LoanDecision`. The partial unique index `loans_one_active_per_book` backs the one-active-loan rule in the database | `LoanPolicyTest` (4 tests), `LibraryApiIT.aMemberBorrowsUpToThreeBooksAndEachBookHasOneActiveLoan`, `verify.sh` steps `loans-book-already-on-loan` and `loans-fourth-rejected` |
| L2 | Due date computed with `Instant.now()`, so tests depend on the wall clock | Java stack Bad sample 11 (`Instant.now()` in `isExpired`) | lint | Rule `clock` in `SourceRules.java`, error names `java.time.Clock` and `platform.TimeConfig`. `LoanService` takes the `Clock` in its constructor | Fixture `past-mistakes/clock/TokenService.java.txt` fails the rule. `LoanPolicyTest.dueDateIsFourteenDaysAfterTheLoanFromTheInjectedClock` |

## Why a higher level did not work

- L2: `Instant.now()` is a public JDK static method. Architecture cannot hide it and the type system accepts it. A lint that names the fix is the highest level left.

## Artifacts

- `backend/src/main/java/com/github/diegopacheco/pstack/features/loans/LoanPolicy.java`
- `backend/src/main/java/com/github/diegopacheco/pstack/features/loans/LoanDecision.java`
- `backend/src/main/resources/schema.sql` (index `loans_one_active_per_book`)
- `backend/src/test/java/com/github/diegopacheco/pstack/features/loans/LoanPolicyTest.java`
- `backend/src/test/java/com/github/diegopacheco/pstack/LibraryApiIT.java`
