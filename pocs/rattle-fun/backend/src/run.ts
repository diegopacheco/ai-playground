import { config } from "./config";

export type RunResult = { readonly exitCode: number; readonly stdout: string; readonly stderr: string; readonly ms: number };

export async function run(cmd: readonly string[], cwd: string): Promise<RunResult> {
  const started = performance.now();
  const proc = Bun.spawn([...cmd], { cwd, stdout: "pipe", stderr: "pipe", env: { ...Bun.env, TERM: "dumb" } });
  const timer = setTimeout(() => proc.kill(), config.commandTimeoutMs);
  const [stdout, stderr, exitCode] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited]);
  clearTimeout(timer);
  return { exitCode, stdout, stderr, ms: Math.round(performance.now() - started) };
}
