export type RattleCheck = { readonly exitCode: number; readonly output: string; readonly checkedAt: string };

export type RattleStatus = {
  readonly container: "running" | "stopped" | "missing";
  readonly startedAt: string;
  readonly compilerBuilt: boolean;
  readonly bootstrapExit: number | null;
  readonly logTail: string;
  readonly check: RattleCheck | null;
};

export type Sources = { readonly antt: Readonly<Record<string, string>>; readonly rattle: Readonly<Record<string, string>> };
