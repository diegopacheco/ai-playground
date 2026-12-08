export type Rule = {
  readonly id: string;
  readonly pattern: RegExp;
  readonly allowedFile: string;
  readonly fix: string;
};

export type Violation = { readonly ruleId: string; readonly file: string; readonly line: number; readonly fix: string };

export const GENERATED = ["src/routeTree.gen.ts"] as const;

export const RULES: readonly Rule[] = [
  { id: "no-comments", pattern: /^\s*(\/\/|\/\*|\*|\{\s*\/\*)/gm, allowedFile: "", fix: "delete the comment, name the code so it explains itself" },
  { id: "no-raw-fetch", pattern: /\bfetch\(/g, allowedFile: "src/shared/http.ts", fix: "call the feature api.ts, which uses http from src/shared/http.ts" },
  { id: "no-console", pattern: /\bconsole\./g, allowedFile: "src/shared/logger.ts", fix: "log with logger from src/shared/logger.ts" },
  { id: "no-any", pattern: /(:\s*any\b|\bas\s+any\b|<any>)/g, allowedFile: "", fix: "type it, or take unknown and narrow it with src/shared/parse.ts" },
];

export function scan(file: string, source: string): Violation[] {
  return RULES.filter((rule) => rule.allowedFile !== file).flatMap((rule) =>
    [...source.matchAll(rule.pattern)].map((m) => ({
      ruleId: rule.id,
      file,
      line: source.slice(0, m.index).split("\n").length,
      fix: rule.fix,
    })),
  );
}
