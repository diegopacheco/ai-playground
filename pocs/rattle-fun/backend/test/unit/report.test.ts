import { describe, expect, test } from "bun:test";
import { parseReport } from "../../src/report";

const admitted = { name: "safe", status: "admitted", errors: [], depends_on_unadmitted: [], counters: { kernel_micros: 12 }, steps: { elaboration: 5, kernel: 3 }, span: { start: [9, 1] } };
const refused = { name: "broken", status: "rejected", errors: [{ kind: "NoProofFound", message: "grind: the goal does not follow." }], depends_on_unadmitted: [], span: { start: [20, 1] } };
const blocked = { name: "downstream", status: "rejected", errors: [{ kind: "DependsOnUnadmitted", message: "x" }], depends_on_unadmitted: ["broken"] };

describe("parseReport", () => {
  test("a declaration counts as proved only when antt says admitted", () => {
    const [a, b] = parseReport(JSON.stringify({ declarations: [admitted, { ...admitted, name: "odd", status: "admitted:with-holes" }] }));
    expect(a?.status).toBe("admitted");
    expect(b?.status).toBe("unchecked");
  });

  test("a refused proof keeps antt's reason so the UI can show why it failed", () => {
    const [d] = parseReport(JSON.stringify({ declarations: [refused] }));
    expect(d?.status).toBe("rejected");
    expect(d?.errors[0]).toBe("NoProofFound: grind: the goal does not follow.");
    expect(d?.line).toBe(20);
  });

  test("a guarantee that rests on a refused lemma is reported as broken, with the lemma named", () => {
    const [d] = parseReport(JSON.stringify({ declarations: [blocked] }));
    expect(d?.status).toBe("rejected");
    expect(d?.blockedBy).toEqual(["broken"]);
  });

  test("costs are summed from elaboration and kernel steps", () => {
    const [d] = parseReport(JSON.stringify({ declarations: [admitted] }));
    expect(d?.steps).toBe(8);
    expect(d?.kernelMicros).toBe(12);
  });

  test("output that is not a report fails loud", () => {
    expect(() => parseReport("{}")).toThrow("no declarations");
  });
});
