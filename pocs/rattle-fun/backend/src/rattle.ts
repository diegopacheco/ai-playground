import { config } from "./config";
import { run } from "./run";

export type RattleCheck = { readonly exitCode: number; readonly output: string; readonly checkedAt: string };
export type RattleStatus = {
  readonly container: "running" | "stopped" | "missing";
  readonly startedAt: string;
  readonly compilerBuilt: boolean;
  readonly bootstrapExit: number | null;
  readonly logTail: string;
  readonly check: RattleCheck | null;
};

async function podman(args: readonly string[]): Promise<{ ok: boolean; out: string }> {
  try {
    const r = await run(["podman", ...args], config.root);
    return { ok: r.exitCode === 0, out: r.stdout.trim() };
  } catch {
    return { ok: false, out: "" };
  }
}

function parseCheck(raw: unknown): RattleCheck | null {
  if (typeof raw !== "object" || raw === null) return null;
  const o: Record<string, unknown> = { ...raw };
  if (typeof o.exitCode !== "number" || typeof o.output !== "string" || typeof o.checkedAt !== "string") return null;
  return { exitCode: o.exitCode, output: o.output, checkedAt: o.checkedAt };
}

async function readCheck(): Promise<RattleCheck | null> {
  const f = Bun.file(config.rattleResult);
  return (await f.exists()) ? parseCheck(await f.json()) : null;
}

export async function rattleStatus(): Promise<RattleStatus> {
  const c = config.rattleContainer;
  const inspect = await podman(["inspect", "-f", "{{.State.Running}} {{.State.StartedAt}}", c]);
  const check = await readCheck();
  if (!inspect.ok) return { container: "missing", startedAt: "", compilerBuilt: false, bootstrapExit: null, logTail: "", check };
  const [running = "false", ...started] = inspect.out.split(" ");
  if (running !== "true") return { container: "stopped", startedAt: started.join(" "), compilerBuilt: false, bootstrapExit: null, logTail: "", check };
  const [built, exit, tail] = await Promise.all([
    podman(["exec", c, "test", "-x", "/src/rattle/rattle/build/rattle"]),
    podman(["exec", c, "cat", "/src/bootstrap.exit"]),
    podman(["exec", c, "tail", "-n", "6", "/src/bootstrap.log"]),
  ]);
  const code = exit.ok ? Number(exit.out) : Number.NaN;
  return {
    container: "running",
    startedAt: started.join(" "),
    compilerBuilt: built.ok,
    bootstrapExit: Number.isInteger(code) ? code : null,
    logTail: tail.out.split("\r").pop() ?? "",
    check,
  };
}

export async function rattleSources(): Promise<Readonly<Record<string, string>>> {
  const files = ["src/lib.rt", "specs/Lib.antt", "proofs/Invariants.antt", "proofs/Lib.antt", "BUILD.bazel"];
  const texts = await Promise.all(files.map((f) => Bun.file(`${config.rattleCrate}/${f}`).text()));
  return Object.fromEntries(files.map((f, i) => [f, texts[i] ?? ""]));
}
