import { describe, expect, test } from "bun:test";
import { config, thumbnail } from "../../src/config";

describe("asset links", () => {
  test("stay inside the folder the game is served from, so it works under a site path", () => {
    const page = "https://site.test/ai-playground/games/jigsaw-3d/";
    const links = [...config.samples.flatMap((s) => [s.url, thumbnail(s)]), ...Object.values(config.models), ...Object.values(config.textures)];
    for (const link of links) expect(new URL(link, page).href).toStartWith(page);
  });
});
