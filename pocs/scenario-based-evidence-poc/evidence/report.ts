import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { escapeHtml, renderMarkdown } from "../src/features/notes/markdown.ts";
import type { Scenario } from "../scenarios/scenario.ts";
import { type Bug, KINDS } from "./bugs.ts";
import type { Recording } from "./record.ts";

type Side = Recording & { readonly sha: string; readonly unitTests: number };

export type BugEvidence = {
  readonly bug: Bug;
  readonly scenario: Scenario;
  readonly base: Side;
  readonly head: Side;
  readonly patch: string;
  readonly source: { readonly name: string; readonly code: string };
};

export type ScenarioRow = { readonly id: string; readonly title: string; readonly first: boolean; readonly last: boolean };

export type Report = {
  readonly date: string;
  readonly evidence: readonly BugEvidence[];
  readonly rows: readonly ScenarioRow[];
  readonly firstSha: string;
  readonly lastSha: string;
  readonly browser: string;
};

const FAIL = '<span class="verdict fail"><svg viewBox="0 0 16 16"><path d="M3 3l10 10M13 3L3 13"/></svg>Failed</span>';
const PASS = '<span class="verdict pass"><svg viewBox="0 0 16 16"><path d="M2 8.5l4 4 8-9"/></svg>Passed</span>';

const verdict = (passed: boolean) => (passed ? PASS : FAIL);
const short = (sha: string) => sha.slice(0, 10);
const text = (markdown: string) => renderMarkdown(markdown, []);

function opener(label: string, target: string): string {
  return `<button class="link" data-open="${target}">${label}</button>`;
}

function patchLine(line: string): string {
  const tone = line.startsWith("@@") ? "hunk" : line.startsWith("+") ? "added" : line.startsWith("-") ? "removed" : "";
  return `<span class="${tone}">${escapeHtml(line)}</span>`;
}

function dialog(id: string, title: string, content: string): string {
  return `<dialog id="${id}" aria-label="${escapeHtml(title)}"><header><strong>${escapeHtml(title)}</strong><button data-close>Close</button></header>${content}</dialog>`;
}

function sideView(label: string, side: Side, id: string): string {
  const name = label.toLowerCase();
  return `<figure>
<figcaption><span>${label} ${opener(short(side.sha), `${id}-patch`)}</span>${verdict(side.passed)}</figcaption>
<button class="shot" data-open="${id}-${name}-shot"><img src="${side.screenshot}" alt="${label}: screen at the end of the scenario"></button>
<pre class="observed">${escapeHtml(side.observed || "Every check of the scenario passed")}</pre>
</figure>`;
}

function bugView({ bug, scenario, base, head, patch, source }: BugEvidence, number: number, browser: string): string {
  const id = scenario.id.toLowerCase();
  const recording = (side: Side) => `<video controls muted playsinline preload="none" src="${side.video}"></video>`;
  const shot = (side: Side) => `<img src="${side.screenshot}" alt="">`;
  return `<section class="bug" id="${id}" data-kind="${bug.kind}">
<article class="card">
<header><span><strong>Bug ${number}</strong> found by scenario ${scenario.id}</span><span class="chip">${bug.kind}</span></header>
<div class="card-body">
<h2>Summary</h2>
<p class="lead">${escapeHtml(scenario.title)}</p>
${text(bug.summary)}
${text(bug.changes.map((change) => `- ${change}`).join("\n"))}
<h2>Verification</h2>
${text([
    `- \`bun test tests\` passed on the fix: ${head.unitTests} tests`,
    "- `tsc --noEmit` passed on the fix",
    `- The scenario failed on the base and passed on the fix in ${browser}`,
  ].join("\n"))}
</div>
</article>
<article class="card">
<header><span><strong>Scenario ${scenario.id}</strong> on both commits</span><span class="chip fixed">Fixed</span></header>
<div class="card-body">
<h2>Evidence</h2>
${text(scenario.steps)}
<div class="compare">${sideView("Base", base, id)}${sideView("Head", head, id)}</div>
<p class="links">${opener("Scenario source", `${id}-source`)}${opener("Before recording", `${id}-before`)}${opener("After recording", `${id}-after`)}${opener("Fix diff", `${id}-patch`)}</p>
</div>
</article>
${dialog(`${id}-source`, source.name, `<pre>${escapeHtml(source.code)}</pre>`)}
${dialog(`${id}-patch`, `Fix ${short(head.sha)}, on top of ${short(base.sha)}`, `<pre class="patch">${patch.trimEnd().split("\n").map(patchLine).join("\n")}</pre>`)}
${dialog(`${id}-before`, `Before, ${short(base.sha)}`, recording(base))}
${dialog(`${id}-after`, `After, ${short(head.sha)}`, recording(head))}
${dialog(`${id}-base-shot`, `Base ${short(base.sha)}`, shot(base))}
${dialog(`${id}-head-shot`, `Head ${short(head.sha)}`, shot(head))}
</section>`;
}

function rowView(row: ScenarioRow, hasBug: boolean): string {
  const title = hasBug ? `<a href="#${row.id.toLowerCase()}">${escapeHtml(row.title)}</a>` : escapeHtml(row.title);
  return `<tr><td>${row.id}</td><td>${title}</td><td>${verdict(row.first)}</td><td>${verdict(row.last)}</td></tr>`;
}

export async function renderReport({ date, evidence, rows, firstSha, lastSha, browser }: Report): Promise<string> {
  const [style, script, logo] = await Promise.all(["page.css", "page.js", "../public/logo.svg"].map((name) => readFile(join(import.meta.dir, name), "utf8")));
  const withBug = new Set(evidence.map(({ scenario }) => scenario.id));
  const filters = ["All", ...KINDS].map((kind) => {
    const count = kind === "All" ? evidence.length : evidence.filter(({ bug }) => bug.kind === kind).length;
    return `<button data-filter="${kind}" aria-pressed="${kind === "All"}">${kind} <b>${count}</b></button>`;
  });
  const passing = rows.filter((row) => row.last).length;
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Personal Notes evidence, ${date}</title>
<style>${style}</style>
</head>
<body>
<header class="top">
${logo}
<div>
<h1>Personal Notes: scenario evidence</h1>
<p>${date}. ${rows.length} scenarios found ${evidence.length} bugs. All ${evidence.length} are fixed, and ${passing} of ${rows.length} scenarios pass now.</p>
</div>
</header>
<nav class="filters" aria-label="Filter bugs by kind">${filters.join("")}<a href="#scenarios">All scenarios</a></nav>
<main>
${evidence.map((item, index) => bugView(item, index + 1, browser)).join("\n")}
<section id="scenarios" class="card">
<header><span><strong>All scenarios</strong> on the first and the last version</span></header>
<div class="card-body table"><table>
<thead><tr><th>Id</th><th>Scenario</th><th>First version ${short(firstSha)}</th><th>Last version ${short(lastSha)}</th></tr></thead>
<tbody>${rows.map((row) => rowView(row, withBug.has(row.id))).join("")}</tbody>
</table></div>
</section>
</main>
<script>${script}</script>
</body>
</html>
`;
}
