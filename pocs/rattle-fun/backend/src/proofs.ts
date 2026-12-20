import { join } from "node:path";
import { config } from "./config";
import { loadGuarantees } from "./catalog";
import { parseReport, type Decl } from "./report";
import { run } from "./run";
import { withWorkspace } from "./workspace";

export type Guarantee = Decl & { readonly title: string; readonly plain: string; readonly why: string; readonly statement: string; readonly proof: string };
export type ProofRun = { readonly verdict: "accepted" | "refused"; readonly ms: number; readonly guarantees: readonly Guarantee[]; readonly lemmas: readonly Decl[] };
export type CheckOutcome = { readonly exitCode: number; readonly ms: number; readonly decls: readonly Decl[] };

export function extractDeclaration(source: string, name: string): { statement: string; proof: string } {
  const blocks = source.split(/\n\s*\n/);
  const block = blocks.find((b) => b.split("\n").some((l) => l.startsWith(`pub ${name} :`)));
  if (!block) return { statement: "", proof: "" };
  const lines = block.split("\n");
  const sig = lines.findIndex((l) => l.startsWith(`pub ${name} :`));
  const signature = lines[sig] ?? "";
  return { statement: signature.slice(signature.indexOf(":") + 1).trim(), proof: lines.slice(sig + 1).join("\n") };
}

export async function checkWorkspace(dir: string): Promise<CheckOutcome> {
  const result = await run([config.anttBin, "report", "src/Guarantees.antt"], dir);
  if (result.exitCode !== 0 && result.exitCode !== 1) throw new Error(`antt report failed with exit ${result.exitCode}: ${result.stderr.slice(0, 500)}`);
  return { exitCode: result.exitCode, ms: result.ms, decls: parseReport(result.stdout) };
}

export async function runProofs(): Promise<ProofRun> {
  const [outcome, infos, source] = await Promise.all([withWorkspace("proofs", checkWorkspace), loadGuarantees(), Bun.file(join(config.proofDir, "src/Guarantees.antt")).text()]);
  const byName = new Map(outcome.decls.map((d) => [d.name, d]));
  const guarantees = infos.map((info) => {
    const decl = byName.get(info.name);
    if (!decl) throw new Error(`guarantee ${info.name} is missing from the proofs`);
    return { ...decl, ...info, ...extractDeclaration(source, info.name) };
  });
  const named = new Set(infos.map((i) => i.name));
  return {
    verdict: outcome.exitCode === 0 ? "accepted" : "refused",
    ms: outcome.ms,
    guarantees,
    lemmas: outcome.decls.filter((d) => !named.has(d.name)),
  };
}
