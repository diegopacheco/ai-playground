import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useGateApi } from "../../api/gateApi";
import type { Proposal } from "../../api/types";

export const actionKeys = {
  shop: ["shop"],
  decisions: ["decisions"],
  scenarios: ["scenarios"],
} as const;

export type Submission = { readonly proposal: Proposal; readonly mode: "verify" | "execute" };

export function useShop() {
  const api = useGateApi();
  return useQuery({ queryKey: actionKeys.shop, queryFn: api.shop });
}

export function useDecisions() {
  const api = useGateApi();
  return useQuery({ queryKey: actionKeys.decisions, queryFn: api.decisions });
}

export function useScenarios() {
  const api = useGateApi();
  return useQuery({ queryKey: actionKeys.scenarios, queryFn: api.scenarios });
}

export function useSubmit() {
  const api = useGateApi();
  const refresh = useRefresh();
  return useMutation({
    mutationFn: ({ proposal, mode }: Submission) => api[mode](proposal),
    onSuccess: refresh,
  });
}

export function useReset() {
  const api = useGateApi();
  const refresh = useRefresh();
  return useMutation({ mutationFn: api.reset, onSuccess: refresh });
}

function useRefresh() {
  const client = useQueryClient();
  return () =>
    Promise.all([
      client.invalidateQueries({ queryKey: actionKeys.shop }),
      client.invalidateQueries({ queryKey: actionKeys.decisions }),
    ]);
}
