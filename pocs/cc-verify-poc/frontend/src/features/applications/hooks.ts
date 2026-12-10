import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { applicationsApi } from "./api";
import type { NewApplication, Review } from "./types";

export const applicationKeys = {
  all: ["applications"] as const,
  detail: (id: number) => [...applicationKeys.all, id] as const,
};

export function useApplications() {
  return useQuery({ queryKey: applicationKeys.all, queryFn: applicationsApi.list });
}

export function useApplication(id: number) {
  return useQuery({ queryKey: applicationKeys.detail(id), queryFn: () => applicationsApi.get(id) });
}

export function useSubmitApplication() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (input: NewApplication) => applicationsApi.submit(input),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: applicationKeys.all }),
  });
}

export function useReview() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (input: Review) => applicationsApi.review(input),
    onSettled: () => queryClient.invalidateQueries({ queryKey: applicationKeys.all }),
  });
}
