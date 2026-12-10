import type { PolicyVersion } from "../versions/types";
import type { Application, Factor } from "./types";

export type Lost = { readonly factor: Factor; readonly lost: number };

export function pointsLost(factors: readonly Factor[]): readonly Lost[] {
  return factors
    .map((factor) => ({ factor, lost: factor.maxPoints - factor.points }))
    .filter((l) => l.lost > 0)
    .sort((a, b) => b.lost - a.lost || a.factor.name.localeCompare(b.factor.name));
}

export function whoDecided(app: Application): string {
  switch (app.decidedBy) {
    case "policy":
      return `Decided automatically by policy ${app.policyVersion}`;
    case "reviewer":
      return "Decided by a reviewer";
    case null:
      return "Waiting for a reviewer";
    default:
      return `Decided by ${app.decidedBy}`;
  }
}

export function hardLimitHit(app: Application, policy: PolicyVersion): boolean {
  return app.paymentSharePercent > policy.maxPaymentSharePercent;
}
