import { describe, expect, test } from "bun:test";

import { PlaceholderError } from "../../src/domain/errors.ts";
import { fill, matches, parseAssignment, placeholders } from "../../src/domain/snippet.ts";

const restart = {
  name: "restart",
  command: "kubectl rollout restart deploy/{{app}} -n {{ns}}",
  description: "Restart a Deployment",
  tags: ["k8s"],
};

describe("fill", () => {
  test("a repeated placeholder is asked for once and filled everywhere", () => {
    expect(placeholders("cp {{f}} {{f}}.bak")).toEqual(["f"]);
    expect(fill("cp {{f}} {{f}}.bak", new Map([["f", "a.txt"]]))).toBe("cp a.txt a.txt.bak");
  });

  test("a missing value is refused so a half filled command is never pasted", () => {
    expect(() => fill(restart.command, new Map([["app", "api"]]))).toThrow(
      new PlaceholderError("Missing values: ns. Pass each one with --set name=value."),
    );
  });

  test("a value for an unknown placeholder is refused so a typo is not ignored", () => {
    expect(() => fill("ls {{dir}}", new Map([["dir", "."], ["dri", "x"]]))).toThrow(
      new PlaceholderError("Unknown placeholders: dri."),
    );
  });

  test("a value that looks like a placeholder or a replace pattern stays as typed", () => {
    expect(fill("echo {{a}} {{b}}", new Map([["a", "{{b}}"], ["b", "$&"]]))).toBe("echo {{b}} $&");
  });

  test("an empty value counts as given", () => {
    expect(fill("ls {{flags}} .", new Map([["flags", ""]]))).toBe("ls  .");
  });
});

describe("parseAssignment", () => {
  test("only the first equals sign splits, so values may contain more", () => {
    expect(parseAssignment("query=a=b")).toEqual(["query", "a=b"]);
  });

  test.each(["novalue", "=value"])("%s has no name=value shape and is refused", (raw) => {
    expect(() => parseAssignment(raw)).toThrow(`expected name=value, got "${raw}"`);
  });
});

describe("matches", () => {
  test("text search ignores case and reads name, command and description", () => {
    for (const match of ["RESTART", "kubectl", "deployment"]) {
      expect(matches(restart, { match })).toBe(true);
    }
    expect(matches(restart, { match: "docker" })).toBe(false);
  });

  test("tag and text must both match so filters narrow the list", () => {
    expect(matches(restart, { tag: "k8s", match: "docker" })).toBe(false);
    expect(matches(restart, { tag: "git", match: "kubectl" })).toBe(false);
  });
});
