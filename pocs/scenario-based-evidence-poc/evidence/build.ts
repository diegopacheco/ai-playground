import { mkdir, mkdtemp, rm, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { $ } from "bun";

export type Build = { readonly sha: string; readonly url: string; readonly unitTests: number; readonly stop: () => Promise<void> };

const ROOT = join(import.meta.dir, "..");

export async function resolveCommit(revision: string): Promise<string> {
  return (await $`git rev-parse --verify ${`${revision}^{commit}`}`.cwd(ROOT).text()).trim();
}

export async function patchOf(sha: string): Promise<string> {
  return $`git show --format= --relative ${sha} -- src`.cwd(ROOT).text();
}

function serve(dist: string) {
  return Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    fetch: async (request) => {
      const asset = Bun.file(join(dist, new URL(request.url).pathname));
      return new Response((await asset.exists()) ? asset : Bun.file(join(dist, "index.html")));
    },
  });
}

async function countUnitTests(directory: string): Promise<number> {
  const { exitCode, stderr } = await $`bun test tests`.cwd(directory).quiet().nothrow();
  const passed = Number(/(\d+) pass/.exec(stderr.toString())?.[1] ?? 0);
  if (exitCode !== 0 || passed === 0) throw new Error(`unit tests failed in ${directory}`);
  return passed;
}

export async function buildCommit(sha: string): Promise<Build> {
  const directory = await mkdtemp(join(tmpdir(), "personal-notes-"));
  const source = join(directory, "app");
  await mkdir(source);
  await $`git archive ${sha} . | tar -x -C ${source}`.cwd(ROOT);
  await symlink(join(ROOT, "node_modules"), join(source, "node_modules"));
  await $`node_modules/.bin/vite build`.cwd(source).quiet();
  await $`node_modules/.bin/tsc --noEmit`.cwd(source).quiet();
  const unitTests = await countUnitTests(source);
  const server = serve(join(source, "dist"));
  const stop = async () => {
    await server.stop(true);
    await rm(directory, { recursive: true, force: true });
  };
  return { sha, url: server.url.href, unitTests, stop };
}
