# Members

A librarian registers a member with a name and an email. One email belongs to one member, and upper or lower case does not make a new email.

## Sub-features

- `members-join` registers a member and returns it with its id.
- `members-read-back` reads one member by id.
- `members-duplicate-email` refuses an email already registered, ignoring case.
- `members-bad-email` refuses a value that is not an email.
- `members-unknown` answers 404 for an id that does not exist.

## How to get to it (user POV)

- Open `http://localhost:5471/members` or choose `Members` in the left menu.
- Call `POST /api/members` and `GET /api/members` on `http://localhost:8471`.

## Driving it with verify.sh and Playwright MCP

Preconditions:

- `./scripts/verify.sh doctor` prints `doctor ok`.

- **All REST steps.** Run `./scripts/verify.sh members`. Every line ends with `PASS` and `artifacts/members/evidence.json` has `"failed":0`.
- **Join.** `POST /api/members` with `ana-<run id>@library.test`. Status `201`.
- **Read back.** `GET /api/members/{id}`. Status `200` and the email in lower case.
- **Duplicate in upper case.** `POST /api/members` with `ANA-<RUN ID>@LIBRARY.TEST`. Status `409`.
- **UI join.** In the form named `Register a member`, fill `Name` and `Email`, then choose `Register member`. The table named `Members` shows the new row.

## Gotchas

- The email is stored in lower case. Compare in lower case.
- `ana@library` is refused because it has no dot after the at sign.
- There is no delete. Verification members stay in the database.
