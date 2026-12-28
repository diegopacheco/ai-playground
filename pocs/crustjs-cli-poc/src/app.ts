import { mcp } from "@crustjs/mcp";
import { defineCommand } from "crustjs";
import { completion } from "crustjs/completion";
import { confirmation, didYouMean, help, json, nextSteps, version } from "crustjs/extensions";

import packageJson from "../package.json" with { type: "json" };
import { addCommand } from "./commands/add.ts";
import { fillCommand } from "./commands/fill.ts";
import { listCommand } from "./commands/list.ts";
import { removeCommand } from "./commands/remove.ts";
import { library } from "./contexts/library.ts";
import { SnippetNotFoundError } from "./domain/errors.ts";

export const app = defineCommand("snip", {
  description: "Save shell commands and fill them in later",
  version: packageJson.version,
})
  .extend(
    help(),
    version(),
    didYouMean(),
    json(),
    confirmation(),
    completion(),
    mcp(),
    nextSteps({
      onError: (error) =>
        error instanceof SnippetNotFoundError
          ? [{ command: listCommand, description: "See what is saved" }]
          : undefined,
    }),
  )
  .provide(library())
  .add(addCommand, listCommand, fillCommand, removeCommand);
