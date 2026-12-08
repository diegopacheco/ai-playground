import { describe, expect, test } from "bun:test";
import { RULES, scan } from "./correct-rules";

const pastMistakes: Readonly<Record<string, { file: string; source: string }>> = {
  "no-comments": { file: "src/features/orders/api.ts", source: "// TODO remove after the release\nexport const x = 1;\n" },
  "no-raw-fetch": {
    file: "src/features/orders/components/Orders.tsx",
    source: 'useEffect(() => {\n  fetch("/api/orders").then((r) => r.json()).then(setOrders);\n}, []);\n',
  },
  "no-console": { file: "src/features/orders/hooks.ts", source: 'console.log("saved", order);\n' },
  "no-any": { file: "src/features/orders/total.ts", source: "function total(items: any): number {\n  return items.length;\n}\n" },
};

describe("every correct rule is proven on the real past mistake it was written for", () => {
  for (const rule of RULES) {
    test(`${rule.id} catches its past mistake and names the fix`, () => {
      const mistake = pastMistakes[rule.id];
      expect(mistake).toBeDefined();
      const found = scan(mistake?.file ?? "", mistake?.source ?? "").filter((v) => v.ruleId === rule.id);
      expect(found.length).toBeGreaterThan(0);
      expect(found[0]?.fix).toBe(rule.fix);
    });
  }
});

describe("the single owners stay allowed", () => {
  test("http.ts may call fetch and logger.ts may call console", () => {
    expect(scan("src/shared/http.ts", "await fetch(url);").filter((v) => v.ruleId === "no-raw-fetch")).toEqual([]);
    expect(scan("src/shared/logger.ts", "console[level](x);").filter((v) => v.ruleId === "no-console")).toEqual([]);
  });

  test("the reported line points at the offending line", () => {
    const found = scan("src/a.ts", "const a = 1;\nconst b = 2;\nconsole.log(a);\n");
    expect(found.map((v) => v.line)).toEqual([3]);
  });
});
