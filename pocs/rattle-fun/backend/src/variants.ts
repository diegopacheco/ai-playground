import { loadVariants, type Variant } from "./catalog";
import { checkWorkspace } from "./proofs";
import { withWorkspace } from "./workspace";

export type VariantResult = Variant & {
  readonly refused: boolean;
  readonly broken: readonly string[];
  readonly expectedBroken: boolean;
  readonly firstError: string;
  readonly ms: number;
};

export function applyBug(source: string, v: Variant): string {
  const parts = source.split(v.find);
  if (parts.length !== 2) throw new Error(`variant ${v.id}: the text to replace must appear exactly once, found ${parts.length - 1}`);
  return parts.join(v.replace);
}

export async function checkVariant(v: Variant): Promise<VariantResult> {
  const outcome = await withWorkspace(`variant-${v.id}`, checkWorkspace, (src) => applyBug(src, v));
  const broken = outcome.decls.filter((d) => d.status !== "admitted").map((d) => d.name);
  const first = outcome.decls.find((d) => d.errors.some((e) => !e.startsWith("DependsOnUnadmitted")));
  return {
    ...v,
    refused: outcome.exitCode === 1,
    broken,
    expectedBroken: v.mustBreak.every((name) => broken.includes(name)),
    firstError: first ? `${first.name}: ${first.errors[0] ?? ""}` : "",
    ms: outcome.ms,
  };
}

export async function runVariants(): Promise<readonly VariantResult[]> {
  const variants = await loadVariants();
  return Promise.all(variants.map(checkVariant));
}
