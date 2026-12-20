import { useQuery } from "@tanstack/react-query";
import { proofsApi } from "./api";

export const proofKeys = {
  all: ["proofs"] as const,
};

export function useProofs() {
  return useQuery({ queryKey: proofKeys.all, queryFn: proofsApi.run, staleTime: 60_000 });
}
