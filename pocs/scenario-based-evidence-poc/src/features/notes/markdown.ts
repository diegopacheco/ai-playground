import type { NoteImage } from "./types.ts";

const ENTITIES: Readonly<Record<string, string>> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const INLINE = /`([^`]+)`|!\[([^\]]*)\]\(([^)\s]+)\)|\[([^\]]+)\]\(((?:[^()\s]|\([^()\s]*\))+)\)|\*\*(\S(?:.*?\S)?)\*\*|\*(\S(?:.*?\S)?)\*|~~(.+?)~~/g;
const SAFE_LINK = /^(https?:|mailto:)/i;
const LIST_ITEM = /^\s*(?:([-*])|(\d+)\.)\s+(.*)$/;
const BLOCK_START = /^(```|#{1,6}\s|>\s?|\s*(?:[-*]|\d+\.)\s+|(?:---|\*\*\*)\s*$)/;

export function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (char) => ENTITIES[char] ?? char);
}

function renderImage(alt: string, target: string, images: readonly NoteImage[]): string {
  const image = images.find(({ id }) => target === `image:${id}`);
  const source = image?.dataUrl ?? (SAFE_LINK.test(target) ? target : undefined);
  return source ? `<img src="${escapeHtml(source)}" alt="${escapeHtml(alt)}">` : `<em>Missing image: ${escapeHtml(alt)}</em>`;
}

function renderLink(label: string, target: string, images: readonly NoteImage[]): string {
  const text = renderInline(label, images);
  return SAFE_LINK.test(target) ? `<a href="${escapeHtml(target)}" target="_blank" rel="noreferrer">${text}</a>` : text;
}

function renderInline(text: string, images: readonly NoteImage[]): string {
  let html = "";
  let last = 0;
  for (const match of text.matchAll(INLINE)) {
    const [whole, code, alt, source, label, target, bold, italic, struck] = match;
    html += escapeHtml(text.slice(last, match.index));
    if (code !== undefined) html += `<code>${escapeHtml(code)}</code>`;
    else if (source !== undefined) html += renderImage(alt ?? "", source, images);
    else if (label !== undefined && target !== undefined) html += renderLink(label, target, images);
    else if (bold !== undefined) html += `<strong>${renderInline(bold, images)}</strong>`;
    else if (italic !== undefined) html += `<em>${renderInline(italic, images)}</em>`;
    else if (struck !== undefined) html += `<s>${renderInline(struck, images)}</s>`;
    last = match.index + whole.length;
  }
  return html + escapeHtml(text.slice(last));
}

function indentOf(line: string): number {
  return line.length - line.trimStart().length;
}

function listTag(line: string): "ul" | "ol" | undefined {
  const item = LIST_ITEM.exec(line);
  if (!item) return undefined;
  return item[1] === undefined ? "ol" : "ul";
}

function renderListItem(rows: readonly string[], images: readonly NoteImage[]): string {
  const [first = "", ...deeper] = rows;
  const text = LIST_ITEM.exec(first)?.[3] ?? "";
  const indent = Math.min(...deeper.map(indentOf));
  const nested = deeper.length > 0 ? renderMarkdown(deeper.map((row) => row.slice(indent)).join("\n"), images) : "";
  const task = /^\[([ xX])\]\s+(.*)$/.exec(text);
  if (!task) return `<li>${renderInline(text, images)}${nested}</li>`;
  const checked = task[1] === " " ? "" : " checked";
  return `<li class="task"><input type="checkbox" disabled${checked}> ${renderInline(task[2] ?? "", images)}${nested}</li>`;
}

function takeWhile(lines: readonly string[], from: number, keep: (line: string) => boolean): string[] {
  const end = lines.findIndex((line, index) => index >= from && !keep(line));
  return lines.slice(from, end === -1 ? undefined : end);
}

type Block = { readonly html: string; readonly next: number };

function renderList(lines: readonly string[], at: number, tag: "ul" | "ol", images: readonly NoteImage[]): Block {
  const line = lines[at] ?? "";
  const base = indentOf(line);
  const rows = takeWhile(lines, at, (row) => row.trim() !== "" && (indentOf(row) > base || listTag(row) === tag));
  const starts = rows.flatMap((row, index) => (indentOf(row) <= base ? [index] : []));
  const html = starts.map((from, index) => renderListItem(rows.slice(from, starts[index + 1]), images)).join("");
  const first = Number(LIST_ITEM.exec(line)?.[2] ?? 1);
  const start = first === 1 ? "" : ` start="${first}"`;
  return { html: `<${tag}${start}>${html}</${tag}>`, next: at + rows.length };
}

function renderBlock(lines: readonly string[], at: number, images: readonly NoteImage[]): Block {
  const line = lines[at] ?? "";
  if (line.startsWith("```")) {
    const code = takeWhile(lines, at + 1, (l) => !l.startsWith("```"));
    return { html: `<pre><code>${escapeHtml(code.join("\n"))}</code></pre>`, next: at + code.length + 2 };
  }
  const heading = /^(#{1,6})\s+(.*)$/.exec(line);
  if (heading) {
    const level = heading[1]?.length ?? 1;
    return { html: `<h${level}>${renderInline(heading[2] ?? "", images)}</h${level}>`, next: at + 1 };
  }
  if (/^(---|\*\*\*)\s*$/.test(line)) return { html: "<hr>", next: at + 1 };
  if (line.startsWith(">")) {
    const quoted = takeWhile(lines, at, (l) => l.startsWith(">"));
    const inner = quoted.map((l) => l.replace(/^>\s?/, "")).join("\n");
    return { html: `<blockquote>${renderMarkdown(inner, images)}</blockquote>`, next: at + quoted.length };
  }
  const tag = listTag(line);
  if (tag) return renderList(lines, at, tag, images);
  const rest = takeWhile(lines, at + 1, (l) => l.trim() !== "" && !BLOCK_START.test(l));
  const paragraph = [line, ...rest].map((l) => renderInline(l, images)).join("<br>");
  return { html: `<p>${paragraph}</p>`, next: at + 1 + rest.length };
}

export function renderMarkdown(source: string, images: readonly NoteImage[]): string {
  const lines = source.split("\n");
  const blocks: string[] = [];
  let at = 0;
  while (at < lines.length) {
    if ((lines[at] ?? "").trim() === "") {
      at += 1;
      continue;
    }
    const block = renderBlock(lines, at, images);
    blocks.push(block.html);
    at = block.next;
  }
  return blocks.join("\n");
}
