import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { applicationsApi } from "./api";
import type { NewApplication } from "./types";

export const applicationKeys = { all: ["applications"] as const };

export function useApplications() {
  return useQuery({ queryKey: applicationKeys.all, queryFn: applicationsApi.list });
}

function useRefreshingMutation<I>(fn: (input: I) => ReturnType<typeof applicationsApi.submit>) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: fn,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: applicationKeys.all }),
  });
}

export function useSubmitApplication() {
  return useRefreshingMutation((input: NewApplication) => applicationsApi.submit(input));
}

export function useApprove() {
  return useRefreshingMutation((id: number) => applicationsApi.approve(id));
}

export function useReject() {
  return useRefreshingMutation((id: number) => applicationsApi.reject(id));
}
