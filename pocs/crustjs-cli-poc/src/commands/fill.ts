import { defineCommand } from "crustjs";
import { z } from "zod";

import { library } from "../contexts/library.ts";
import { fill, parseAssignment, SnippetName } from "../domain/snippet.ts";

export const fillCommand = defineCommand("fill", {
  description: "Print a snippet with its placeholders filled, without running it",
  mcp: { readOnlyHint: true, openWorldHint: false },
})
  .use(library)
  .args({ name: "name", schema: SnippetName, description: "Snippet to print" })
  .flags({
    set: {
      type: "string",
      short: "s",
      multiple: true,
      parse: parseAssignment,
      valueName: "name=value",
      description: "One placeholder value as name=value, repeat for more than one",
    },
  })
  .result(z.object({ name: z.string(), command: z.string() }))
  .action(async ({ args, flags, ctx }) => {
    const snippet = await (await ctx.library).get(args.name);
    return { name: snippet.name, command: fill(snippet.command, new Map(flags.set)) };
  })
  .print(({ command }) => command);
