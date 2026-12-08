# Books

A librarian adds a book with a 13 digit ISBN, a title and an author, and sees it in the catalog. A wrong ISBN, a blank title or a second copy of the same ISBN is refused with a message.

## Sub-features

- `books-add` adds a book and returns it with its id.
- `books-read-back` reads one book by id.
- `books-list` lists every book in the catalog.
- `books-duplicate-isbn` refuses an ISBN that is already in the catalog.
- `books-bad-check-digit` refuses an ISBN whose check digit is wrong.
- `books-blank-title` refuses a blank title.
- `books-unknown` answers 404 for an id that does not exist.

## How to get to it (user POV)

- Open `http://localhost:5471/books` or choose `Books` in the left menu.
- Call `POST /api/books` and `GET /api/books` on `http://localhost:8471`.

## Driving it with verify.sh and Playwright MCP

Preconditions:

- `./scripts/verify.sh doctor` prints `doctor ok`.

- **All REST steps.** Run `./scripts/verify.sh books`. Every line ends with `PASS` and `artifacts/books/evidence.json` has `"failed":0`.
- **Add.** `POST /api/books` with a fresh valid ISBN. Status `201` and the body has the same `isbn`.
- **Read back.** `GET /api/books/{id}`. Status `200` and the same ISBN.
- **Duplicate.** `POST /api/books` with the same ISBN. Status `409` and detail `already exists`.
- **Bad check digit.** `POST /api/books` with the last digit changed. Status `400` and detail with `check digit`.
- **UI add.** In the form named `Add a book`, fill `ISBN` with `9780134685991`, `Title` and `Author`, then choose `Add book`. The table named `Books` shows the new row. Choosing `Add book` again shows an alert `already exists`.

## Gotchas

- Only ISBN-13 is accepted. ISBN-10 is refused on purpose.
- Hyphens are removed, so `978-0-13-468599-1` and `9780134685991` are the same book.
- There is no delete. Verification data stays in the database, marked with the run id.
- The sample ISBN `9780134685991` is refused after its first use. Use a new one per manual run.
