import { mkdir, readFile, readdir } from "node:fs/promises";
import { join } from "node:path";
import { type Browser, chromium } from "@playwright/test";
import { scenarios } from "../scenarios/index.ts";
import type { Scenario } from "../scenarios/scenario.ts";
import { type Bug, bugs, FIRST_VERSION } from "./bugs.ts";
import { buildCommit, patchOf, resolveCommit } from "./build.ts";
import { record, runOnce } from "./record.ts";
import { type BugEvidence, renderReport, type ScenarioRow } from "./report.ts";

const ROOT = join(import.meta.dir, "..");
const SLOW_MS = 220;
const WORKERS = 4;

const total = bugs.length + 1;
let step = 0;

function progress(text: string): void {
  process.stdout.write(`Progress ${step}/${total}: ${text}\n`);
}

function scenarioOf(id: string): Scenario {
  const scenario = scenarios.find((candidate) => candidate.id === id);
  if (!scenario) throw new Error(`unknown scenario ${id}`);
  return scenario;
}

async function sourceOf(id: string): Promise<{ name: string; code: string }> {
  const name = (await readdir(join(ROOT, "scenarios"))).find((file) => file.startsWith(`${id.toLowerCase()}-`));
  if (!name) throw new Error(`no source for ${id}`);
  return { name: `scenarios/${name}`, code: await readFile(join(ROOT, "scenarios", name), "utf8") };
}

async function recordCommit(browser: Browser, scenario: Scenario, sha: string) {
  const build = await buildCommit(sha);
  try {
    return { sha, unitTests: build.unitTests, ...(await record(browser, scenario, build.url)) };
  } finally {
    await build.stop();
  }
}

async function collect(slow: Browser, fast: Browser, bug: Bug): Promise<BugEvidence> {
  const scenario = scenarioOf(bug.scenario);
  const browser = scenario.fullSpeed ? fast : slow;
  const base = await recordCommit(browser, scenario, await resolveCommit(`${bug.fix}^`));
  const head = await recordCommit(browser, scenario, await resolveCommit(bug.fix));
  if (base.passed) throw new Error(`${bug.scenario} passed before the fix, so it proves nothing`);
  if (!head.passed) throw new Error(`${bug.scenario} still fails after the fix: ${head.observed}`);
  step += 1;
  progress(`${bug.scenario} failed on ${base.sha.slice(0, 10)} and passed on ${head.sha.slice(0, 10)}`);
  return { bug, scenario, base, head, patch: await patchOf(head.sha), source: await sourceOf(bug.scenario) };
}

async function collectAll(slow: Browser, fast: Browser): Promise<BugEvidence[]> {
  const evidence = new Map<Bug, BugEvidence>();
  const queue = [...bugs];
  const work = async () => {
    for (let bug = queue.shift(); bug; bug = queue.shift()) evidence.set(bug, await collect(slow, fast, bug));
  };
  await Promise.all(Array.from({ length: WORKERS }, work));
  return bugs.flatMap((bug) => evidence.get(bug) ?? []);
}

async function runAll(browser: Browser, sha: string): Promise<Map<string, boolean>> {
  const build = await buildCommit(sha);
  const results = new Map<string, boolean>();
  try {
    for (const scenario of scenarios) results.set(scenario.id, (await runOnce(browser, scenario, build.url)).passed);
  } finally {
    await build.stop();
  }
  return results;
}

const now = new Date();
const today = [now.getFullYear(), now.getMonth() + 1, now.getDate()].map((part) => String(part).padStart(2, "0")).join("-");
const date = process.argv[2] ?? today;
const slow = await chromium.launch({ headless: true, slowMo: SLOW_MS });
const fast = await chromium.launch({ headless: true });

try {
  progress("building and recording every bug before and after its fix");
  const evidence = await collectAll(slow, fast);

  const firstSha = await resolveCommit(FIRST_VERSION);
  const lastSha = await resolveCommit("HEAD");
  const first = await runAll(fast, firstSha);
  const last = await runAll(fast, lastSha);
  const rows: ScenarioRow[] = scenarios.map(({ id, title }) => ({ id, title, first: first.get(id) === true, last: last.get(id) === true }));
  step += 1;
  progress(`all scenarios: ${rows.filter((row) => row.last).length} of ${rows.length} pass on ${lastSha.slice(0, 10)}`);

  const directory = join(ROOT, "evidences", date);
  await mkdir(directory, { recursive: true });
  const html = await renderReport({ date, evidence, rows, firstSha, lastSha, browser: `Chromium ${fast.version()}` });
  await Bun.write(join(directory, "index.html"), html);
  process.stdout.write(`report: evidences/${date}/index.html, ${(html.length / 1024 / 1024).toFixed(1)} MB\n`);
  if (rows.some((row) => !row.last)) throw new Error("some scenarios fail on the last version");
} finally {
  await slow.close();
  await fast.close();
}
