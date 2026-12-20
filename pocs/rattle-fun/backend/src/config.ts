import { resolve } from "node:path";

const root = resolve(import.meta.dir, "../..");

function port(value: string | undefined, fallback: number): number {
  const n = Number(value ?? fallback);
  if (!Number.isInteger(n) || n <= 0) throw new Error(`invalid port: ${value}`);
  return n;
}

export const config = {
  root,
  port: port(Bun.env.BACKEND_PORT, 8787),
  anttBin: Bun.env.ANTT_BIN ?? resolve(root, ".deps/rattle/antt/target/release/antt"),
  anttLib: resolve(root, ".deps/rattle/antt/lib"),
  proofDir: resolve(root, "antt"),
  workDir: resolve(root, ".run/work"),
  rattleCrate: resolve(root, "rattle/elevator"),
  rattleResult: resolve(root, ".run/rattle-result.json"),
  rattleContainer: Bun.env.RATTLE_CONTAINER ?? "rattle-fun-rattle",
  commandTimeoutMs: 60_000,
} as const;
