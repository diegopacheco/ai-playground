import { useQuery } from "@tanstack/react-query";
import { rattleApi } from "./api";

export const rattleKeys = {
  status: ["rattle", "status"] as const,
  sources: ["rattle", "sources"] as const,
};

export function useRattleStatus() {
  return useQuery({ queryKey: rattleKeys.status, queryFn: rattleApi.status, refetchInterval: 30_000 });
}

export function useSources() {
  return useQuery({ queryKey: rattleKeys.sources, queryFn: rattleApi.sources, staleTime: Infinity });
}
