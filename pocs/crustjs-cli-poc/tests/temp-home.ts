import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

export type TempHome = { readonly path: string; readonly env: Record<string, string>; remove(): Promise<void> };

export async function createTempHome(): Promise<TempHome> {
  const path = await mkdtemp(join(tmpdir(), "snip-"));
  return {
    path,
    env: { PATH: process.env.PATH ?? "", HOME: path, XDG_DATA_HOME: path, NO_COLOR: "1" },
    remove: () => rm(path, { recursive: true }),
  };
}
