import { describe, expect, test } from "bun:test";
import type { PolicyVersion } from "../versions/types";
import { hardLimitHit, pointsLost, whoDecided } from "./explain";
import type { Application, Factor } from "./types";

const f = (name: string, points: number, maxPoints: number): Factor => ({ name, points, maxPoints, detail: "" });
const P1: PolicyVersion = { version: "P1", name: "", maxPaymentSharePercent: 45, approveFrom: 70, reviewFrom: 50 };
const P2: PolicyVersion = { version: "P2", name: "", maxPaymentSharePercent: 40, approveFrom: 75, reviewFrom: 60 };

const base = {
  paymentSharePercent: 42,
  decidedBy: "policy",
  policyVersion: "P1",
};

function app(over: Partial<Application>): Application {
  return { ...base, ...over } as unknown as Application;
}

describe("the why page leads with the factors that cost the most points", () => {
  test("factors are sorted by points lost, biggest first, and full marks are left out", () => {
    const lost = pointsLost([f("Credit score", 29, 40), f("Debt to income", 30, 30), f("Job stability", 0, 15), f("Loan term", 5, 10)]);
    expect(lost.map((l) => [l.factor.name, l.lost])).toEqual([
      ["Job stability", 15],
      ["Credit score", 11],
      ["Loan term", 5],
    ]);
  });

  test("ties are broken by name so the order is stable between reloads", () => {
    expect(pointsLost([f("Loan term", 5, 10), f("Co-borrower", 0, 5)]).map((l) => l.factor.name)).toEqual(["Co-borrower", "Loan term"]);
  });

  test("a perfect score has nothing to explain", () => {
    expect(pointsLost([f("Credit score", 40, 40)])).toEqual([]);
  });
});

describe("the hard payment limit is judged with the policy the application was decided with", () => {
  test("42% passes under P1 but hits the limit under P2", () => {
    expect(hardLimitHit(app({}), P1)).toBe(false);
    expect(hardLimitHit(app({}), P2)).toBe(true);
  });

  test("exactly at the limit is not over it", () => {
    expect(hardLimitHit(app({ paymentSharePercent: 45 }), P1)).toBe(false);
    expect(hardLimitHit(app({ paymentSharePercent: 45.1 }), P1)).toBe(true);
  });
});

describe("who decided is always spelled out", () => {
  test("policy, reviewer and still open read differently", () => {
    expect(whoDecided(app({ decidedBy: "policy", policyVersion: "P2" }))).toBe("Decided automatically by policy P2");
    expect(whoDecided(app({ decidedBy: "reviewer" }))).toBe("Decided by a reviewer");
    expect(whoDecided(app({ decidedBy: null }))).toBe("Waiting for a reviewer");
  });
});
