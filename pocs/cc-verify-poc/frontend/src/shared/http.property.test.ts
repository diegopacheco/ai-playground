import { describe, expect, test } from "bun:test";
import { detailOf } from "./http";
import { forAll } from "./testing/property";

const WORDS = ["detail", "error", "timestamp", "status", "path", "message", "title"];

describe("an error shown to the user is never a raw response body", () => {
  test("a ProblemDetail shows its detail, anything else shows a short readable line without JSON", () => {
    forAll(20_000, (r) => {
      const kind = r.int(0, 4);
      if (kind === 0) return "<html><body>" + r.text("abc<>/ ", 40) + "</body></html>";
      if (kind === 1) return r.text("abc{}[]\":, 0123", 60);
      if (kind === 2) return "";
      const obj: Record<string, unknown> = {};
      for (let i = 0; i < r.int(0, 5); i++) {
        obj[r.pick(WORDS)] = r.pick<unknown>([r.text("abc {}\"", 20), r.int(0, 999), null, true, "", { nested: 1 }]);
      }
      return JSON.stringify(obj);
    }, (body) => {
      const status = 400;
      const shown = detailOf(body, status);
      let detail: unknown;
      try {
        const parsed: unknown = JSON.parse(body);
        detail = typeof parsed === "object" && parsed !== null && "detail" in parsed ? parsed.detail : undefined;
      } catch {
        detail = undefined;
      }
      if (typeof detail === "string" && detail.trim() !== "") {
        expect(shown).toBe(detail);
        return;
      }
      expect(shown.length).toBeGreaterThan(0);
      if (body.trim() !== "") expect(shown).not.toBe(body);
      expect(shown).not.toContain("timestamp");
      expect(shown).not.toContain("{");
      expect(/^[A-Za-z ]{1,40} \(400\)$|^request failed with 400$/.test(shown)).toBe(true);
    });
  });
});
