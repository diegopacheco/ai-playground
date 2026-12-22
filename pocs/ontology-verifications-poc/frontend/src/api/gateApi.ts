import { createContext, useContext } from "react";
import {
  decodeDecision,
  decodeDecisions,
  decodeLint,
  decodeOntology,
  decodeScenarioResults,
  decodeScenarios,
  decodeShop,
} from "./decoders";
import { request } from "./http";
import type { Decision, LintResult, Ontology, Proposal, Scenario, ScenarioResult, Shop } from "./types";

export type GateApi = {
  readonly shop: () => Promise<Shop>;
  readonly decisions: () => Promise<readonly Decision[]>;
  readonly verify: (proposal: Proposal) => Promise<Decision>;
  readonly execute: (proposal: Proposal) => Promise<Decision>;
  readonly reset: () => Promise<Shop>;
  readonly scenarios: () => Promise<readonly Scenario[]>;
  readonly runScenarios: () => Promise<readonly ScenarioResult[]>;
  readonly ontology: () => Promise<Ontology>;
  readonly lint: () => Promise<readonly LintResult[]>;
};

export const httpGateApi: GateApi = {
  shop: () => request("GET", "/shop", decodeShop),
  decisions: () => request("GET", "/decisions", decodeDecisions),
  verify: (proposal) => request("POST", "/actions/verify", decodeDecision, proposal),
  execute: (proposal) => request("POST", "/actions/execute", decodeDecision, proposal),
  reset: () => request("POST", "/reset", decodeShop),
  scenarios: () => request("GET", "/scenarios", decodeScenarios),
  runScenarios: () => request("POST", "/scenarios/run", decodeScenarioResults),
  ontology: () => request("GET", "/ontology", decodeOntology),
  lint: () => request("GET", "/lint", decodeLint),
};

export const GateApiContext = createContext<GateApi>(httpGateApi);

export function useGateApi(): GateApi {
  return useContext(GateApiContext);
}
