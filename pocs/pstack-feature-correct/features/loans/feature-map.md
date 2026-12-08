# Loans

A librarian lends a book to a member for 14 days and records the return. A book has one active loan at a time, and a member holds at most 3 books.

## Sub-features

- `loans-lend` lends a book and sets the due date 14 days later.
- `loans-book-already-on-loan` refuses a book that has an active loan.
- `loans-return` records the return of an active loan.
- `loans-return-twice` refuses to return the same loan twice.
- `loans-fourth-rejected` refuses a 4th active loan for one member.
- `loans-unknown-book` answers 404 when the book does not exist.
- `loans-list` lists every loan, active and returned.

## How to get to it (user POV)

- Open `http://localhost:5471/loans` or choose `Loans` in the left menu.
- Call `POST /api/loans`, `POST /api/loans/{id}/return` and `GET /api/loans` on `http://localhost:8471`.

## Driving it with verify.sh and Playwright MCP

Preconditions:

- `./scripts/verify.sh doctor` prints `doctor ok`.
- The journey creates its own member and 4 books first (`loans-setup-*` steps).

- **All REST steps.** Run `./scripts/verify.sh loans`. Every line ends with `PASS` and `artifacts/loans/evidence.json` has `"failed":0`.
- **Lend.** `POST /api/loans` with `bookId` and `memberId`. Status `201` and `"active":true`.
- **Same book again.** Status `409` and detail `book is already on loan`.
- **Return twice.** First `POST /api/loans/{id}/return` gives `200` and `"active":false`. The second gives `409`.
- **Limit.** After 3 active loans, the 4th gives `409` and detail `member already has 3 active loans`.
- **UI lend.** In the form named `Lend a book`, pick a `Member` and a `Book`, then choose `Lend book`. The table named `Loans` shows the loan with a `Return book` button. Lending a book marked `(on loan)` shows an alert.

## Gotchas

- Two requests for the same book at the same moment can both pass the check. The database index `loans_one_active_per_book` refuses the second one with `409 already exists`.
- The due date comes from the server clock, not the browser.
- Returned loans stay in the list with their return date.
