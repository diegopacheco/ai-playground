import { createStore, fileLock } from "@crustjs/store";
import { z } from "zod";

import type { SnippetStorage } from "../domain/library.ts";
import { Snippet } from "../domain/snippet.ts";

export function createFileStorage(dirPath: string): SnippetStorage {
  const store = createStore({
    dirPath,
    name: "snippets",
    fields: { snippets: { schema: z.array(Snippet).default([]) } },
    lock: fileLock(),
  });
  return {
    read: async () => (await store.read()).snippets,
    update: async (change) => {
      await store.update(({ snippets }) => ({ snippets: [...change(snippets)] }));
    },
  };
}
