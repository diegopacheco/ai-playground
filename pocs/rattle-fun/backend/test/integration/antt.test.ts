import { describe, expect, test } from "bun:test";
import { loadVariants } from "../../src/catalog";
import { runProofs } from "../../src/proofs";
import { simulate, type CarState } from "../../src/simulate";
import { checkVariant } from "../../src/variants";

describe("the real elevator model", () => {
  test("AnTT accepts every guarantee with no hole and no axiom", async () => {
    const run = await runProofs();
    expect(run.verdict).toBe("accepted");
    expect(run.guarantees.length).toBe(7);
    for (const g of run.guarantees) expect({ name: g.name, status: g.status }).toEqual({ name: g.name, status: "admitted" });
    expect(run.guarantees.every((g) => g.statement.length > 0)).toBe(true);
  }, 30_000);
});

describe("buggy variants must not prove", async () => {
  const variants = await loadVariants();
  test("there are variants to try", () => expect(variants.length).toBeGreaterThanOrEqual(5));
  for (const v of variants) {
    test(`${v.id}: AnTT refuses it and the guarantee it violates is no longer proved`, async () => {
      const r = await checkVariant(v);
      expect(r.refused).toBe(true);
      expect(r.expectedBroken).toBe(true);
      expect(r.firstError.length).toBeGreaterThan(0);
    }, 30_000);
  }
});

function monitor(trace: readonly CarState[]): string[] {
  const faults: string[] = [];
  trace.slice(1).forEach((now, i) => {
    const before = trace[i];
    if (!before) return;
    const moved = now.floor !== before.floor;
    if (moved && (before.doorsOpen || now.doorsOpen)) faults.push(`step ${i + 1}: moved with doors open`);
    if (Math.abs(now.floor - before.floor) > 1) faults.push(`step ${i + 1}: jumped floors`);
    if (now.floor < 0 || now.floor > 4) faults.push(`step ${i + 1}: left the shaft`);
    const served = now.queue.length < before.queue.length;
    if (served && (before.queue[0] !== now.floor || !now.doorsOpen)) faults.push(`step ${i + 1}: dropped a call it did not serve`);
  });
  return faults;
}

describe("simulation runs the proved step function", () => {
  test.each([
    [{ floor: 0, doorsOpen: false, calls: [3, 1] }],
    [{ floor: 4, doorsOpen: true, calls: [0, 4, 2] }],
    [{ floor: 2, doorsOpen: false, calls: [2, 2] }],
    [{ floor: 1, doorsOpen: false, calls: [4, 0, 3, 1, 2, 4, 0, 1] }],
  ])("%p: every call served in order, the trace breaks no guarantee", async (input) => {
    const sim = await simulate(input);
    expect(sim.trace.length).toBe(sim.steps + 1);
    expect(sim.trace[0]).toEqual({ floor: input.floor, doorsOpen: input.doorsOpen, queue: input.calls });
    expect(monitor(sim.trace)).toEqual([]);
    const servedAt = sim.trace.filter((s, i) => i > 0 && s.queue.length < (sim.trace[i - 1]?.queue.length ?? 0)).map((s) => s.floor);
    expect(servedAt).toEqual(input.calls);
    expect(sim.trace.at(-1)?.queue).toEqual([]);
  }, 30_000);
});
