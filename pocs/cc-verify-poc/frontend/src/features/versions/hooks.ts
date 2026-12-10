import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { versionsApi } from "./api";
import type { SwitchVersions } from "./types";

export const versionKeys = { all: ["versions"] as const };

export function useVersions() {
  return useQuery({ queryKey: versionKeys.all, queryFn: versionsApi.get });
}

export function useSwitchVersions() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (input: SwitchVersions) => versionsApi.switchTo(input),
    onSuccess: (data) => queryClient.setQueryData(versionKeys.all, data),
  });
}
