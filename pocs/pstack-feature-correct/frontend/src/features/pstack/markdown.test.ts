import { describe, expect, test } from "bun:test";
import { firstTable, listItems, parseDoc, section } from "./markdown";

const featureMap = [
  "# Books",
  "",
  "Add and list the catalog.",
  "",
  "## Sub-features",
  "",
  "- `books-add` adds a book.",
  "- `books-list` lists books.",
  "",
  "## Gotchas",
  "",
  "- ISBN needs a check digit.",
].join("\n");

const correct = [
  "# Books: correct",
  "",
  "## Mistake classes",
  "",
  "| ID | Class | Level |",
  "|---|---|---|",
  "| B1 | reach into repository | architecture |",
  "| B2 | raw isbn string | types |",
].join("\n");

describe("feature map parsing drives the Feature map tab", () => {
  test("each H2 becomes a section so the four pstack headings render as panels", () => {
    const doc = parseDoc(featureMap);
    expect(doc.title).toBe("Books");
    expect(doc.summary).toBe("Add and list the catalog.");
    expect(doc.sections.map((s) => s.title)).toEqual(["Sub-features", "Gotchas"]);
  });

  test("sub-features are counted from the list so the overview shows the real number", () => {
    expect(listItems(section(parseDoc(featureMap), "Sub-features"))).toHaveLength(2);
  });
});

describe("correct parsing drives the Correct tab", () => {
  test("the mistake class table keeps every row and its enforcement level", () => {
    const table = firstTable(section(parseDoc(correct), "Mistake classes"));
    expect(table?.header).toEqual(["ID", "Class", "Level"]);
    expect(table?.rows.map((r) => r[2])).toEqual(["architecture", "types"]);
  });

  test("a missing section gives an empty result instead of a crash", () => {
    expect(listItems(section(parseDoc(correct), "Sub-features"))).toEqual([]);
    expect(firstTable(section(parseDoc(featureMap), "Mistake classes"))).toBeUndefined();
  });
});
