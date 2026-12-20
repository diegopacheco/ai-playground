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

export type Guarantee = Decl & { readonly title: string; readonly plain: string; readonly why: string; readonly statement: string; readonly proof: string };

export type ProofRun = { readonly verdict: "accepted" | "refused"; readonly ms: number; readonly guarantees: readonly Guarantee[]; readonly lemmas: readonly Decl[] };
