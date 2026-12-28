import { afterEach, beforeEach, expect, test } from "bun:test";
import { join } from "node:path";

import { z } from "zod";

import { createTempHome, type TempHome } from "../temp-home.ts";

const LAUNCHER = join(import.meta.dir, "../../.crust/root/bin/snip.js");

const Reply = z.object({ id: z.number(), result: z.record(z.string(), z.unknown()) });
const ToolList = z.object({ tools: z.array(z.object({ name: z.string() })) });

let home: TempHome;

beforeEach(async () => {
  home = await createTempHome();
});

afterEach(() => home.remove());

async function snip(argv: readonly string[]) {
  const child = Bun.spawn(["node", LAUNCHER, ...argv], {
    env: home.env,
    stdin: "ignore",
    stdout: "pipe",
    stderr: "pipe",
  });
  const [stdout, stderr, exitCode] = await Promise.all([child.stdout.text(), child.stderr.text(), child.exited]);
  return { stdout, stderr, exitCode };
}

async function callMcp(requests: readonly { method: string; params: object }[]) {
  const handshake = {
    method: "initialize",
    params: { protocolVersion: "2025-11-25", capabilities: {}, clientInfo: { name: "e2e", version: "1.0.0" } },
  };
  const [first, ...rest] = [handshake, ...requests].map((request, id) =>
    JSON.stringify({ jsonrpc: "2.0", id, ...request }),
  );
  const initialized = JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" });
  const server = Bun.spawn(["node", LAUNCHER, "mcp"], { env: home.env, stdin: "pipe", stdout: "pipe" });
  server.stdin.write([first, initialized, ...rest, ""].join("\n"));
  const replies = await readReplies(server.stdout, requests.length + 1);
  server.stdin.end();
  expect(await server.exited).toBe(0);
  return replies.toSorted((a, b) => a.id - b.id).slice(1).map(({ result }) => result);
}

async function readReplies(stdout: ReadableStream<Uint8Array>, count: number) {
  const decoder = new TextDecoder();
  let text = "";
  for await (const chunk of stdout) {
    text += decoder.decode(chunk, { stream: true });
    const lines = text.split("\n").slice(0, -1);
    if (lines.length >= count) {
      return lines.map((line) => Reply.parse(JSON.parse(line)));
    }
  }
  throw new Error(`the server closed before sending ${count} replies: ${text}`);
}

test("the built binary keeps snippets between runs", async () => {
  expect((await snip(["add", "greet", "echo {{word}}"])).exitCode).toBe(0);
  expect(await snip(["fill", "greet", "-s", "word=hi"])).toEqual({ stdout: "echo hi\n", stderr: "", exitCode: 0 });
});

test("processes saving at the same time lose nothing", async () => {
  const names = Array.from({ length: 8 }, (_, index) => `job-${index}`);

  const saves = await Promise.all(names.map((name) => snip(["add", name, "ls"])));

  expect(saves.map(({ exitCode }) => exitCode)).toEqual(names.map(() => 0));
  const { stdout } = await snip(["list", "--json"]);
  expect(JSON.parse(stdout).map(({ name }: { name: string }) => name)).toEqual(names);
}, 20_000);

test("an agent sees every command except rm, so it cannot delete snippets", async () => {
  const [listed] = await callMcp([{ method: "tools/list", params: {} }]);

  expect(ToolList.parse(listed).tools.map(({ name }) => name).toSorted()).toEqual(["add", "fill", "list"]);
});

test("an agent fills a snippet the user saved in the terminal", async () => {
  await snip(["add", "greet", "echo {{word}}"]);

  const [filled] = await callMcp([
    { method: "tools/call", params: { name: "fill", arguments: { name: "greet", set: ["word=hi"] } } },
  ]);

  expect(filled?.structuredContent).toEqual({ name: "greet", command: "echo hi" });
});
