import { defineCommand } from "crustjs";
import { confirmation } from "crustjs/extensions";
import { z } from "zod";

import { library } from "../contexts/library.ts";
import { SnippetName } from "../domain/snippet.ts";

export const removeCommand = defineCommand("rm", { description: "Delete a snippet", mcp: false })
  .use(library, confirmation)
  .args({ name: "name", schema: SnippetName, description: "Snippet to delete" })
  .result(z.object({ removed: z.string() }))
  .action(async ({ args, ctx }) => {
    const snippets = await ctx.library;
    const { name, command } = await snippets.get(args.name);
    const ask = await ctx.confirm;
    await ask(`Delete ${name} (${command})?`);
    await snippets.remove(name);
    return { removed: name };
  })
  .print(({ removed }) => `Deleted ${removed}`);
