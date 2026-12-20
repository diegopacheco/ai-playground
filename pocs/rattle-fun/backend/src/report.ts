export type DeclStatus = "admitted" | "rejected" | "unchecked";

export type Decl = {
  readonly name: string;
  readonly status: DeclStatus;
  readonly line: number;
  readonly kernelMicros: number;
  readonly steps: number;
  readonly errors: readonly string[];
  readonly blockedBy: readonly string[];
};

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function num(v: unknown): number {
  return typeof v === "number" ? v : 0;
}

function strings(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
}

function parseDecl(raw: unknown): Decl {
  if (!isRecord(raw) || typeof raw.name !== "string") throw new Error("invalid declaration in antt report");
  const counters = isRecord(raw.counters) ? raw.counters : {};
  const steps = isRecord(raw.steps) ? raw.steps : {};
  const span = isRecord(raw.span) && Array.isArray(raw.span.start) ? raw.span.start : [0];
  const errors = Array.isArray(raw.errors) ? raw.errors.filter(isRecord).map((e) => `${String(e.kind)}: ${String(e.message)}`) : [];
  const status: DeclStatus = raw.status === "admitted" ? "admitted" : errors.length > 0 ? "rejected" : "unchecked";
  return {
    name: raw.name,
    status,
    line: num(span[0]),
    kernelMicros: num(counters.kernel_micros),
    steps: num(steps.elaboration) + num(steps.kernel),
    errors,
    blockedBy: strings(raw.depends_on_unadmitted),
  };
}

export function parseReport(json: string): readonly Decl[] {
  const raw: unknown = JSON.parse(json);
  if (!isRecord(raw) || !Array.isArray(raw.declarations)) throw new Error("antt report has no declarations");
  return raw.declarations.map(parseDecl);
}
