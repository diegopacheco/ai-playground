import { useQuery } from "@tanstack/react-query";
import { statesApi } from "./api";

export const stateKeys = { all: ["states"] as const };

export function useStates() {
  return useQuery({ queryKey: stateKeys.all, queryFn: statesApi.list, staleTime: Infinity });
}
