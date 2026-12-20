import { http } from "../../shared/http";
import { arr, num, obj, str, strings, type Obj } from "../../shared/parse";
import type { Decl, DeclStatus, Guarantee, ProofRun } from "./types";

function status(o: Obj): DeclStatus {
  const s = str(o, "status");
  if (s === "admitted" || s === "rejected" || s === "unchecked") return s;
  throw new Error(`unknown status ${s}`);
}

export function parseDecl(raw: unknown): Decl {
  const o = obj(raw, "declaration");
  return { name: str(o, "name"), status: status(o), line: num(o, "line"), kernelMicros: num(o, "kernelMicros"), steps: num(o, "steps"), errors: strings(o, "errors"), blockedBy: strings(o, "blockedBy") };
}

function parseGuarantee(raw: unknown): Guarantee {
  const o = obj(raw, "guarantee");
  return { ...parseDecl(raw), title: str(o, "title"), plain: str(o, "plain"), why: str(o, "why"), statement: str(o, "statement"), proof: str(o, "proof") };
}

export function parseProofRun(raw: unknown): ProofRun {
  const o = obj(raw, "proof run");
  const verdict = str(o, "verdict");
  if (verdict !== "accepted" && verdict !== "refused") throw new Error(`unknown verdict ${verdict}`);
  return { verdict, ms: num(o, "ms"), guarantees: arr(o, "guarantees", parseGuarantee), lemmas: arr(o, "lemmas", parseDecl) };
}

export const proofsApi = {
  run: () => http.get("/proofs", parseProofRun),
};
