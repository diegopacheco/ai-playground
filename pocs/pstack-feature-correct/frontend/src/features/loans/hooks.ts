import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { loansApi } from "./api";
import type { NewLoan } from "./types";

export const loanKeys = { all: ["loans"] as const };

export function useLoans() {
  return useQuery({ queryKey: loanKeys.all, queryFn: loansApi.list });
}

export function useLend() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (input: NewLoan) => loansApi.create(input),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: loanKeys.all }),
  });
}

export function useGiveBack() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (id: number) => loansApi.giveBack(id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: loanKeys.all }),
  });
}
