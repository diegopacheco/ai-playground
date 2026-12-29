export const KINDS = ["Data loss", "Wrong result", "Friction"] as const;

export type Bug = {
  readonly scenario: string;
  readonly kind: (typeof KINDS)[number];
  readonly summary: string;
  readonly changes: readonly string[];
  readonly fix: string;
};

export const FIRST_VERSION = "af35c663";

export const bugs: readonly Bug[] = [
  {
    scenario: "S01",
    kind: "Data loss",
    summary: "When you type fast and reload at once, the last words are gone.",
    changes: [
      "Start each save at once. Before, each one waited in line behind a refresh of the whole list.",
      "Keep a small copy of the unsaved text in `localStorage` until the save ends, and recover it on the next start.",
    ],
    fix: "7148b2834c72",
  },
  {
    scenario: "S27",
    kind: "Data loss",
    summary: "With one note open in two tabs, a single key in the old tab erases what the other tab wrote.",
    changes: [
      "Announce every write to the other tabs with a `BroadcastChannel`.",
      "Other tabs read the notes again and the open editor loads the newer copy.",
    ],
    fix: "041a4752d7be",
  },
  {
    scenario: "S26",
    kind: "Data loss",
    summary: "After importing a newer copy of the open note, the editor still shows the old text. The next key overwrites the import.",
    changes: [
      "Compare the stored `updatedAt` with the last one this editor wrote.",
      "Load the stored note in the editor when it is newer.",
    ],
    fix: "45a27e28c97f",
  },
  {
    scenario: "S11",
    kind: "Data loss",
    summary: "When you drop a photo together with a PDF, the PDF is refused and the photo is lost too.",
    changes: [
      "Read every file on its own, so one refused file does not cancel the others.",
      "Name each refused file in the message.",
    ],
    fix: "be6e2a9111e1",
  },
  {
    scenario: "S14",
    kind: "Data loss",
    summary: "Spreadsheets copy cells as text and as a picture. The paste adds the picture and loses the text.",
    changes: [
      "When the clipboard has plain text, let the browser paste the text.",
      "A copied picture alone is still added as an image.",
    ],
    fix: "1c4ab79cfa93",
  },
  {
    scenario: "S23",
    kind: "Wrong result",
    summary: "At 21:30 in Los Angeles, the backup file is named with the date of tomorrow.",
    changes: [
      "Build the file name from the local date instead of the UTC date.",
    ],
    fix: "8ccf53f5a415",
  },
  {
    scenario: "S10",
    kind: "Wrong result",
    summary: "An image added to a reopened note lands before the first word.",
    changes: [
      "Remember the last cursor place.",
      "Without one, put the image after the text.",
    ],
    fix: "603f282b697c",
  },
  {
    scenario: "S08",
    kind: "Wrong result",
    summary: "Search does not find `~/.zshrc`, even with that exact text in a note.",
    changes: [
      "Remove only paired Markdown marks from the text that search reads.",
      "Keep a lone `~`, `*` or backtick.",
    ],
    fix: "39c446fecc8f",
  },
  {
    scenario: "S05",
    kind: "Wrong result",
    summary: "With a search active, a new note does not show in the list.",
    changes: [
      "Clear the search when `New note` is pressed.",
    ],
    fix: "dc9af616b505",
  },
  {
    scenario: "S16",
    kind: "Wrong result",
    summary: "The preview of `2 * 3 * 4` loses both asterisks and turns the 3 italic.",
    changes: [
      "Treat a mark as bold or italic only when it touches the word.",
    ],
    fix: "f3d351326f95",
  },
  {
    scenario: "S17",
    kind: "Wrong result",
    summary: "A link that ends in `Rust_(fungus)` is cut at the first closing parenthesis and opens the wrong page.",
    changes: [
      "Accept balanced parentheses inside a link address.",
      "Use the same rule for the text that search reads.",
    ],
    fix: "ec56871a94e4",
  },
  {
    scenario: "S18",
    kind: "Wrong result",
    summary: "Step 2 of a recipe is shown as step 1 when a paragraph sits between the steps.",
    changes: [
      "Start a numbered list at the number that was typed.",
    ],
    fix: "ecf9fa9d5d4c",
  },
  {
    scenario: "S19",
    kind: "Wrong result",
    summary: "Items under an item are shown at the same level.",
    changes: [
      "Render deeper lines as a list inside their item.",
      "Mixed numbered and bulleted levels work too.",
    ],
    fix: "5b99ffd22033",
  },
  {
    scenario: "S22",
    kind: "Wrong result",
    summary: "A long title with an emoji gives a file name that ends in a broken character.",
    changes: [
      "Cut the name by whole characters, not by UTF-16 units.",
    ],
    fix: "25509bbbb018",
  },
  {
    scenario: "S04",
    kind: "Friction",
    summary: "A double click on `New note` leaves an extra empty note in the list.",
    changes: [
      "Ignore the second click of a double click.",
    ],
    fix: "6a0b00b31a6c",
  },
  {
    scenario: "S03",
    kind: "Friction",
    summary: "Words typed right after `New note` go nowhere.",
    changes: [
      "Put the cursor in the title when an empty note opens.",
    ],
    fix: "4b66735a2ae4",
  },
  {
    scenario: "S20",
    kind: "Friction",
    summary: "A long address makes the preview scroll sideways.",
    changes: [
      "Wrap long words in the preview.",
      "Wrap them in exported HTML too.",
    ],
    fix: "85af9b643b80",
  },
  {
    scenario: "S09",
    kind: "Friction",
    summary: "The list shows raw `[x]` marks in the text under the title.",
    changes: [
      "Leave task marks out of the text shown in the list.",
    ],
    fix: "dd2cde85c677",
  },
  {
    scenario: "S29",
    kind: "Friction",
    summary: "On a phone, a note with a long line makes the list wider than the screen. The `New note` button is cut off.",
    changes: [
      "Let the only column shrink to the screen width, so long text ends in dots.",
    ],
    fix: "08568bd672f0",
  },
  {
    scenario: "S30",
    kind: "Friction",
    summary: "Items under a task sit under the checkbox, as if they were at the same level.",
    changes: [
      "Indent a list that sits inside a task.",
      "Use the same rule in exported HTML.",
    ],
    fix: "0aa0c7928ffe",
  },
];
