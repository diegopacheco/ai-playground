import { cp, mkdir, rm } from "node:fs/promises";
import { join } from "node:path";
import { config } from "./config";

export async function withWorkspace<T>(name: string, use: (dir: string) => Promise<T>, edit?: (elevator: string) => string): Promise<T> {
  const dir = join(config.workDir, `${name}-${crypto.randomUUID()}`);
  await mkdir(dir, { recursive: true });
  try {
    await cp(join(config.proofDir, "src"), join(dir, "src"), { recursive: true });
    const project = { name: "elevator", mounts: { std: config.anttLib, native: join(config.anttLib, "native") }, "native-extensions": ["nat"] };
    await Bun.write(join(dir, "antt-project.json"), JSON.stringify(project));
    if (edit) {
      const file = join(dir, "src/Elevator.antt");
      await Bun.write(file, edit(await Bun.file(file).text()));
    }
    return await use(dir);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}
