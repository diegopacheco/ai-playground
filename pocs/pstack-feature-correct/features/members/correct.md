# Members: correct

Mistake classes for the members feature. Same evidence source as books: the operator's instruction files, not commit history. I did not verify incident counts.

## Mistake classes

| ID | Mistake class | Evidence | Level | Artifact | Proof |
|---|---|---|---|---|---|
| M1 | Email kept as a raw `String`, so `Ana@x.io` and `ana@x.io` become two members | Stack rule "validation at the boundary" | types | `Email` record validates the shape and lowercases in its constructor. `NewMember` only takes an `Email` | `EmailTest.lowercasesSoTheUniqueConstraintCatchesTheSamePersonTwice`, `verify.sh` step `members-duplicate-email` |
| M2 | Loans reach into `MemberRepository` to check a member exists | Stack rule "small public surface" | architecture | `MemberRepository` and `Member` are package-private. `MemberDirectory.exists` is the supported way | `ArchitectureTest.loansCannotReachIntoTheMembersRepository` expects `MemberRepository is not public` |

## Why a higher level did not work

- M1: a string cannot be hidden by package rules. The `Email` type is the highest level that stops the bad value.

## Artifacts

- `backend/src/main/java/com/github/diegopacheco/pstack/features/members/Email.java`
- `backend/src/main/java/com/github/diegopacheco/pstack/features/members/MemberRepository.java` (package-private)
- `backend/src/test/java/com/github/diegopacheco/pstack/features/members/EmailTest.java`
- `backend/src/test/java/com/github/diegopacheco/pstack/correct/ArchitectureTest.java`
