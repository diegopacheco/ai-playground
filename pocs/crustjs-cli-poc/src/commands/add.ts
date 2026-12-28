import { defineCommand } from "crustjs";
import { nextSteps } from "crustjs/extensions";

import { library } from "../contexts/library.ts";
import { placeholders, Snippet, SnippetName } from "../domain/snippet.ts";

export const addCommand = defineCommand("add", {
  description: "Save a shell command under a name",
  mcp: { readOnlyHint: false, destructiveHint: false, openWorldHint: false },
})
  .use(library, nextSteps)
  .args(
    { name: "name", schema: SnippetName, description: "Lowercase letters, digits and dashes" },
    { name: "command", schema: Snippet.shape.command, description: "Command text, with {{name}} for each value to fill" },
  )
  .flags({
    description: { type: "string", short: "d", default: "", description: "What the command does" },
    tag: { type: "string", short: "t", multiple: true, description: "Tag, repeat for more than one" },
  })
  .result(Snippet)
  .action(async ({ args, flags, ctx }) => {
    const saved = await (await ctx.library).add({
      name: args.name,
      command: args.command,
      description: flags.description,
      tags: flags.tag ?? [],
    });
    const values = placeholders(saved.command).map((name) => ` --set ${name}=VALUE`);
    (await ctx.nextSteps).add(`snip fill ${saved.name}${values.join("")}`, "Print it ready to run");
    return saved;
  })
  .print((saved) => `Saved ${saved.name}`);
