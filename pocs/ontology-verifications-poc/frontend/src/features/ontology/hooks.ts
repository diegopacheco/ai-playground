import { useQuery } from "@tanstack/react-query";
import { useGateApi } from "../../api/gateApi";

export const ontologyKeys = { all: ["ontology"] } as const;

export function useOntology() {
  const api = useGateApi();
  return useQuery({ queryKey: ontologyKeys.all, queryFn: api.ontology, staleTime: Infinity });
}
