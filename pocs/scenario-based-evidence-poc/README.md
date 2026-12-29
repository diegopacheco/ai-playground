<img src="public/logo.svg" width="96" alt="Personal Notes logo"/>

# Personal Notes

A notes app that runs in the browser. Write notes in Markdown, add images, search, export, and move notes with a backup file. There is no server: notes and images stay in your browser.

The app is verified with scenario based evidence. Each scenario is a real user story. When a scenario finds a bug, the same steps run on the commit before the fix and on the fix, and both results go to a report with screens, videos and the diff.

## How it works?

1. **Write.** Every change is saved to IndexedDB. A small copy of the unsaved text goes to `localStorage` first, so closing the page in the middle of a save loses nothing.
2. **Images.** An added, pasted or dropped image is stored inside its note, and the text gets a line like `![lake.png](image:id)`.
3. **Preview.** One Markdown renderer makes the HTML for the preview and for the HTML export. It escapes everything typed, so a note cannot run a script.
4. **Search.** Letters are compared without accents or case, and the match is highlighted in the original text.
5. **Verify.** `scripts/evidence.sh` builds both commits of each fix, runs the scenario on both, and writes `evidences/<date>/index.html`. It stops with an error if the scenario passes before the fix or fails after it.

## Architecture

![Architecture](docs/architecture.png)

## Features

* **Create and edit**: a new note opens with the cursor in the title, and there is no save button to forget.
* **Images**: pick, paste or drop them. Images over 10 MB and other file types are refused by name.
* **Markdown preview**: headings, bold, italic, strike, code, quotes, links, images, task lists and lists inside lists.
* **Pin**: keeps a note on top of the list.
* **Delete with undo**: undo brings back the text, the images and the pin. It is offered for 8 seconds.
* **Search**: `resume` finds `résumé`, and every word must be in the note.
* **Export one note**: as Markdown or HTML, with the images inside the file.
* **Export all and import**: one JSON file. An import never replaces a newer note.
* **Several tabs**: a change in one tab shows in the others.
* **Phone layout**: the list and the note take turns on small screens.

## Evidence report

The report is one HTML file: [evidences/2026-12-29/index.html](evidences/2026-12-29/index.html). Styles, screenshots, videos and diffs are inside it, so it opens without a server or network. GitHub shows the source of HTML files, so clone the repository and open the file in a browser.

It answers one question for each bug: was it really there, and is it really gone? The same scenario runs on the commit before the fix, called **Base**, and on the fix commit, called **Head**. Base must fail and Head must pass. If not, the tool stops and writes no report.

### The report

![Evidence report](printscreens/08-evidence-report.png)

The top line has the totals: 30 scenarios found 20 bugs, and all 20 are fixed. The buttons filter the bugs by kind:

| Kind | Bugs | What it means |
|---|---|---|
| Data loss | 5 | Text or images that a person wrote were gone |
| Wrong result | 9 | The app showed or exported something incorrect |
| Friction | 6 | The app was right but got in the way |

### One bug

![One bug in the report](printscreens/09-evidence-bug.png)

Each bug has two cards. This one is bug 8: search did not find `~/.zshrc`.

| Part | What it tells |
|---|---|
| Summary | The rule that must hold, what went wrong, and what changed in the code |
| Verification | The checks that ran on the fix commit: unit tests, types and the scenario |
| Evidence | The steps to repeat it by hand and what must happen |
| Base, Failed | The screen before the fix. Here the search says `0 of 1 note` |
| Head, Passed | The screen after the fix. The note is listed and the match is highlighted |
| Expected and Received | The check that failed on Base: 1 note expected, 0 received |

### Recordings

![After recording](printscreens/10-evidence-recording.png)

**Before recording** and **After recording** play the whole scenario on each commit. Most run in slow motion so a person can follow them. S01 and S04 run at full speed, because their bugs depend on timing.

### Fix diff

![Fix diff](printscreens/11-evidence-fix-diff.png)

**Fix diff**, or a click on a commit id, shows the code that fixed the bug. **Scenario source** shows the code that ran the steps.

### All scenarios

![All scenarios](printscreens/12-evidence-scenarios.png)

The table at the end has all 30 scenarios on the first and on the last version of the app. The 10 that passed from the start are there too, so it is clear what was checked and had no bug. A title with a link goes to its bug.

### Add a scenario

1. Create a file in `scenarios/` and list it in `scenarios/index.ts`. It runs as an e2e test at once.
2. If it fails, fix the bug in its own commit.
3. Add the bug and its commit to `evidence/bugs.ts` and run `./scripts/evidence.sh`. It takes about 3 minutes.

## Stack

* **TypeScript 7**: strict types, with every imported file parsed from `unknown`.
* **Bun 1.5**: installs, runs the unit tests and the evidence tool.
* **Vite 8**: dev server and build.
* **React 19.3**: the user interface.
* **TanStack Router, Query and Form**: typed routes, one cached list of notes, and the state of the open note.
* **IndexedDB**: keeps notes and images without a server.
* **Playwright**: drives headless Chromium for the scenarios, the recordings and the printscreens.

There is no Markdown, search or date library.

## Contracts

There is no REST API. The app has two routes, `/` and `/notes/$noteId`, and this storage API in `src/features/notes/api.ts`:

| Call | What it does |
|---|---|
| `list()` | Recovers unsaved text once, then reads all notes |
| `create()` | Stores an empty note and returns it |
| `saveDraft(id, draft, now)` | Stores title, body and images of one note |
| `setPinned(id, pinned)` | Pins or unpins a note |
| `remove(id)` / `put(note)` | Deletes a note / puts it back for undo |
| `importAll(notes)` | Stores the notes that are new or newer, and returns how many |

The backup file:

```json
{
  "format": "personal-notes-backup",
  "version": 1,
  "notes": [
    { "id": "...", "title": "...", "body": "...", "pinned": false, "createdAt": 0, "updatedAt": 0, "images": [{ "id": "...", "name": "lake.png", "dataUrl": "data:image/png;base64,..." }] }
  ]
}
```

## Key data structures and design decisions

* **`Note` holds its images** as data URLs. Delete, undo, export and backup work on one value. The price is that saving a note writes its images again.
* **Rules are pure functions** in `note.ts`, `search.ts`, `markdown.ts`, `backup.ts` and `exporting.ts`, tested without a browser.
* **`updatedAt` settles conflicts.** The editor loads the stored note only when it is newer than its own last write. When two tabs type at the same moment, the last save wins.
* **A `Scenario` is data plus one `run(page)` function.** The e2e tests and the evidence tool use the same list.
* **One commit per bug fix**, so the parent commit is always the version with the bug.

## How to run

```bash
./scripts/setup.sh
./scripts/start-all.sh
./scripts/ui.sh
```

Tests:

```bash
./scripts/test-all.sh
```

## Printscreens

**First visit.** An empty list says what to do next.

![First visit](printscreens/01-first-visit.png)

**Write.** A pinned note with a task list and two images. The strip at the bottom removes images.

![Write](printscreens/02-write.png)

**Preview.** The same note rendered, with the images in place.

![Preview](printscreens/03-preview.png)

**Search.** `resume` finds and highlights the accented words in the title and in the text.

![Search](printscreens/04-search.png)

**Delete and undo.** The note leaves the list and can be brought back.

![Delete and undo](printscreens/05-delete-and-undo.png)

**On a phone.** The list, and a note after opening it.

<p>
<img src="printscreens/06-phone-list.png" width="260" alt="Note list on a phone"/>
<img src="printscreens/07-phone-note.png" width="260" alt="Note on a phone"/>
</p>

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs dependencies and the Playwright Chromium |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-frontend.sh` | Builds and type checks the frontend |
| `./scripts/start-all.sh` | Starts the app and prints its full link |
| `./scripts/status.sh` | Shows the app port as UP or DOWN |
| `./scripts/test-all.sh` | Runs every test suite |
| `./scripts/unit-test.sh` | Runs the unit tests |
| `./scripts/e2e-test.sh` | Builds the app and runs the scenarios against it |
| `./scripts/evidence.sh` | Writes the evidence report of today. Pass a date to pick the folder |
| `./scripts/printscreens.sh` | Retakes the printscreens of the app and of the latest evidence report |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops the app |

Ports are declared in `scripts/ports.env`.

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/status.sh
./scripts/ui.sh
./scripts/stop-all.sh
```
