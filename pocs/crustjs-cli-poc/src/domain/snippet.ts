import { z } from "zod";

import { PlaceholderError } from "./errors.ts";

export const SnippetName = z
  .string()
  .regex(/^[a-z0-9][a-z0-9-]*$/, "use lowercase letters, digits and dashes");

export const Snippet = z.object({
  name: SnippetName,
  command: z.string().trim().min(1, "the command is empty"),
  description: z.string(),
  tags: z.array(z.string()),
});

export type Snippet = z.infer<typeof Snippet>;

export type SnippetFilter = { readonly tag?: string; readonly match?: string };

const PLACEHOLDER = /\{\{([a-zA-Z][\w-]*)\}\}/g;

export function placeholders(command: string): readonly string[] {
  return [...new Set([...command.matchAll(PLACEHOLDER)].flatMap((found) => found[1] ?? []))];
}

export function fill(command: string, values: ReadonlyMap<string, string>): string {
  const names = placeholders(command);
  const missing = names.filter((name) => !values.has(name));
  if (missing.length > 0) {
    throw new PlaceholderError(`Missing values: ${missing.join(", ")}. Pass each one with --set name=value.`);
  }
  const unknown = [...values.keys()].filter((name) => !names.includes(name));
  if (unknown.length > 0) {
    throw new PlaceholderError(`Unknown placeholders: ${unknown.join(", ")}.`);
  }
  return command.replace(PLACEHOLDER, (whole, name: string) => values.get(name) ?? whole);
}

export function parseAssignment(raw: string): readonly [name: string, value: string] {
  const split = raw.indexOf("=");
  if (split < 1) {
    throw new Error(`expected name=value, got "${raw}"`);
  }
  return [raw.slice(0, split), raw.slice(split + 1)];
}

export function matches(snippet: Snippet, { tag, match }: SnippetFilter): boolean {
  const text = `${snippet.name} ${snippet.command} ${snippet.description}`.toLowerCase();
  return (
    (tag === undefined || snippet.tags.includes(tag)) &&
    (match === undefined || text.includes(match.toLowerCase()))
  );
}
