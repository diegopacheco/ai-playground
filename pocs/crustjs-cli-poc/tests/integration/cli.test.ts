import { afterEach, beforeEach, expect, test } from "bun:test";
import { join } from "node:path";

import { captureExecute } from "crustjs/testing";
import { runInteractive } from "crustjs/testing/interactive";

import { app } from "../../src/app.ts";
import { createTempHome, type TempHome } from "../temp-home.ts";

let home: TempHome;

beforeEach(async () => {
  home = await createTempHome();
});

afterEach(() => home.remove());

const snip = (...argv: string[]) => captureExecute(app, argv, { env: home.env });

async function saveGreeting(): Promise<void> {
  const saved = await snip("add", "greet", "echo {{word}}", "-t", "fun", "-t", "text");
  expect(saved.exitCode).toBe(0);
}

test("a saved snippet comes back filled, with only the command on stdout so it can be piped", async () => {
  await saveGreeting();

  expect(await snip("fill", "greet", "--set", "word=hi")).toEqual({
    stdout: "echo hi\n",
    stderr: "",
    exitCode: 0,
  });
});

test("--json returns the stored data so scripts do not parse the table", async () => {
  await saveGreeting();

  const { stdout } = await snip("list", "--tag", "text", "--json");

  expect(JSON.parse(stdout)).toEqual([
    { name: "greet", command: "echo {{word}}", description: "", tags: ["fun", "text"] },
  ]);
});

test("a missing snippet exits 1 and points to the list", async () => {
  const { stderr, exitCode } = await snip("fill", "nope");

  expect(exitCode).toBe(1);
  expect(stderr).toContain('No snippet named "nope".');
  expect(stderr).toContain("snip list");
});

test("domain errors carry a code under --json so agents can branch on it", async () => {
  await saveGreeting();

  const duplicate = await snip("add", "greet", "ls", "--json");
  const unfilled = await snip("fill", "greet", "--json");

  expect(JSON.parse(duplicate.stderr).code).toBe("DUPLICATE_SNIPPET");
  expect(JSON.parse(unfilled.stderr).code).toBe("PLACEHOLDER_MISMATCH");
});

test.each([["Bad Name", "ls"], ["ok", "   "]])("add %p %p is a usage error and saves nothing", async (name, command) => {
  expect((await snip("add", name, command)).exitCode).toBe(2);
  expect((await snip("list")).stdout).toBe("No snippets found.\n");
});

test("rm without a terminal or --yes keeps the snippet", async () => {
  await saveGreeting();

  const refused = await snip("rm", "greet", "--json");

  expect(JSON.parse(refused.stderr).code).toBe("CONFIRMATION_REQUIRED");
  expect((await snip("list")).stdout).toContain("greet");
});

test.each([["n", 1, true], ["y", 0, false]] as const)("answering %p to rm exits %p, still saved: %p", async (key, exitCode, kept) => {
  await saveGreeting();

  const session = runInteractive(app, ["rm", "greet"], { env: home.env });
  await session.waitFor(/Delete greet/);
  session.type(key);
  session.keys("return");

  expect((await session.done).exitCode).toBe(exitCode);
  expect((await snip("list")).stdout.includes("greet")).toBe(kept);
});

test.each(["{ broken", '{"snippets":[{"name":1}]}'])("the damaged file %p is reported and never replaced", async (damaged) => {
  const path = join(home.path, "snip", "snippets.json");
  await Bun.write(path, damaged);

  expect((await snip("add", "greet", "ls")).exitCode).toBe(1);
  expect(await Bun.file(path).text()).toBe(damaged);
});
