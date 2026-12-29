import { titleOf } from "./note.ts";
import type { Note } from "./types.ts";

export type Range = { readonly start: number; readonly end: number };
type Folded = { readonly text: string; readonly starts: readonly number[] };

const SNIPPET_LENGTH = 90;
const SNIPPET_LEAD = 24;

function fold(text: string): Folded {
  let folded = "";
  const starts: number[] = [];
  let index = 0;
  for (const char of text) {
    const plain = char.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase();
    folded += plain;
    for (let i = 0; i < plain.length; i++) starts.push(index);
    index += char.length;
  }
  return { text: folded, starts };
}

function termsOf(query: string): string[] {
  return fold(query).text.split(/\s+/).filter(Boolean);
}

export function plainText(body: string): string {
  return body
    .replace(/!\[[^\]]*\]\([^)]*\)/g, "")
    .replace(/\[([^\]]+)\]\((?:[^()]|\([^()]*\))*\)/g, "$1")
    .replace(/^\s*(#{1,6}|>|[-*]|\d+\.)\s+(\[[ xX]\]\s+)?/gm, "")
    .replace(/(\*\*|~~|`)(.+?)\1/g, "$2")
    .replace(/\*(\S(?:.*?\S)?)\*/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

export function findRanges(text: string, query: string): Range[] {
  const folded = fold(text);
  const ranges: Range[] = [];
  for (const term of termsOf(query)) {
    let at = folded.text.indexOf(term);
    while (at !== -1) {
      const end = at + term.length;
      ranges.push({ start: folded.starts[at] ?? 0, end: folded.starts[end] ?? text.length });
      at = folded.text.indexOf(term, end);
    }
  }
  return mergeRanges(ranges);
}

function mergeRanges(ranges: readonly Range[]): Range[] {
  const merged: Range[] = [];
  for (const range of ranges.toSorted((a, b) => a.start - b.start)) {
    const last = merged.at(-1);
    if (last && range.start <= last.end) merged[merged.length - 1] = { start: last.start, end: Math.max(last.end, range.end) };
    else merged.push(range);
  }
  return merged;
}

export function searchNotes(notes: readonly Note[], query: string): Note[] {
  const terms = termsOf(query);
  return notes.filter((note) => {
    const text = fold(`${titleOf(note)} ${plainText(note.body)}`).text;
    return terms.every((term) => text.includes(term));
  });
}

export function snippetOf(body: string, query: string): string {
  const text = plainText(body);
  const first = findRanges(text, query)[0]?.start ?? 0;
  const start = first > SNIPPET_LENGTH - SNIPPET_LEAD ? first - SNIPPET_LEAD : 0;
  const end = start + SNIPPET_LENGTH;
  return `${start > 0 ? "…" : ""}${text.slice(start, end)}${end < text.length ? "…" : ""}`;
}
