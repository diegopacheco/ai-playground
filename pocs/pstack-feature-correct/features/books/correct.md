# Books: correct

Mistake classes for the books feature, each fixed at the highest level that works. Source of evidence: this repo is new and has no commit history, so the classes come from the operator's agent instruction files (the global CLAUDE.md and the java stack rules). Each rule there exists because agents were corrected for it before. I did not verify how many times each mistake happened.

## Mistake classes

| ID | Mistake class | Evidence | Level | Artifact | Proof |
|---|---|---|---|---|---|
| B1 | Another feature reads or writes books through `BookRepository` and skips the rules in `BookCatalog` | Stack rule "small public surface" and "repositories per aggregate" | architecture | `BookRepository` and the `Book` entity are package-private in `features/books`. The only public entry is `BookCatalog` | `ArchitectureTest.loansCannotReachIntoTheBooksRepository` compiles a class in `features.loans` that imports `BookRepository` and expects `BookRepository is not public` |
| B2 | ISBN passed around as a raw `String`, so a typo creates a phantom book | Stack rule "validation at the boundary, inside the domain values are already valid" | types | `Isbn` record checks 13 digits and the check digit in its constructor. `NewBook` only takes an `Isbn` | `IsbnTest.rejectsAWrongCheckDigitBecauseATypoWouldCreateAPhantomBook`, `verify.sh` step `books-bad-check-digit` |
| B3 | Controller talks to the repository or `JdbcTemplate` | Java stack Bad sample 8 (controller with `JdbcTemplate`) | lint | Rule `controller-no-repository` in `backend/src/test/java/.../correct/SourceRules.java`. Its error names `BookCatalog`, `MemberDirectory` or `LoanService` | Fixture `past-mistakes/controller-no-repository/OrderController.java.txt` fails the rule in `CorrectRulesTest` |

## Why a higher level did not work

- B2: architecture cannot stop a `String` from flowing around. A type can, so types is the highest level that works.
- B3: the controller lives in the same package as `BookRepository`, so package-private access does not stop it, and the compiler accepts it. A lint whose error names the service is the next level.

## Artifacts

- `backend/src/main/java/com/github/diegopacheco/pstack/features/books/Isbn.java`
- `backend/src/main/java/com/github/diegopacheco/pstack/features/books/BookRepository.java` (package-private)
- `backend/src/test/java/com/github/diegopacheco/pstack/correct/ArchitectureTest.java`
- `backend/src/test/java/com/github/diegopacheco/pstack/features/books/IsbnTest.java`
- `backend/src/test/resources/correct/past-mistakes/controller-no-repository/OrderController.java.txt`
