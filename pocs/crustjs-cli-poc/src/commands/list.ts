import { table } from "@crustjs/format";
import { defineCommand } from "crustjs";
import { z } from "zod";

import { library } from "../contexts/library.ts";
import { Snippet } from "../domain/snippet.ts";

export const listCommand = defineCommand("list", {
  description: "List saved snippets",
  aliases: ["ls"],
  mcp: { readOnlyHint: true, openWorldHint: false },
})
  .use(library)
  .flags({
    tag: { type: "string", short: "t", description: "Only snippets with this tag" },
    match: { type: "string", short: "m", description: "Only snippets containing this text" },
  })
  .result(z.array(Snippet))
  .action(async ({ flags, ctx }) => (await ctx.library).list(flags))
  .print((snippets) =>
    snippets.length === 0
      ? "No snippets found."
      : table(snippets, {
          columns: [
            { header: "NAME", value: ({ name }) => name },
            { header: "COMMAND", value: ({ command }) => command },
            { header: "TAGS", value: ({ tags }) => tags.join(", ") },
            { header: "DESCRIPTION", value: ({ description }) => description },
          ],
        }),
  );
