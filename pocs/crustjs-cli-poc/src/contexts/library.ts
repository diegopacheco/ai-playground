import { dataDir } from "@crustjs/store";
import { defineContext } from "crustjs";

import { SnippetLibrary } from "../domain/library.ts";
import { createFileStorage } from "../storage/file-storage.ts";

export const library = defineContext("library").setup(
  () => new SnippetLibrary(createFileStorage(dataDir("snip"))),
);
