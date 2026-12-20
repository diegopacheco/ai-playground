import { useQuery } from "@tanstack/react-query";
import { variantsApi } from "./api";

export const variantKeys = {
  all: ["variants"] as const,
};

export function useVariants() {
  return useQuery({ queryKey: variantKeys.all, queryFn: variantsApi.run, staleTime: 60_000 });
}
