import { expect, test } from "bun:test";

import { DuplicateSnippetError, SnippetNotFoundError } from "../../src/domain/errors.ts";
import { SnippetLibrary, type SnippetStorage } from "../../src/domain/library.ts";
import type { Snippet } from "../../src/domain/snippet.ts";

function memoryStorage(initial: readonly Snippet[] = []): SnippetStorage {
  let snippets = initial;
  return {
    read: async () => snippets,
    update: async (change) => {
      snippets = change(snippets);
    },
  };
}

const snippet = (name: string, command = "ls"): Snippet => ({ name, command, description: "", tags: [] });

test("a duplicate name is refused so a saved command is never overwritten", async () => {
  const library = new SnippetLibrary(memoryStorage([snippet("up", "docker up")]));

  await expect(library.add(snippet("up", "podman up"))).rejects.toBeInstanceOf(DuplicateSnippetError);

  expect((await library.get("up")).command).toBe("docker up");
});

test("the list is sorted by name so its order does not depend on when things were saved", async () => {
  const library = new SnippetLibrary(memoryStorage([snippet("b"), snippet("c"), snippet("a")]));

  expect((await library.list()).map(({ name }) => name)).toEqual(["a", "b", "c"]);
});

test("remove deletes only the named snippet and fails when it is missing", async () => {
  const library = new SnippetLibrary(memoryStorage([snippet("a"), snippet("b")]));

  await library.remove("a");

  expect((await library.list()).map(({ name }) => name)).toEqual(["b"]);
  await expect(library.remove("a")).rejects.toBeInstanceOf(SnippetNotFoundError);
});
