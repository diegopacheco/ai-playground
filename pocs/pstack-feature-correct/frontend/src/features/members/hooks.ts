import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { membersApi } from "./api";
import type { NewMember } from "./types";

export const memberKeys = { all: ["members"] as const };

export function useMembers() {
  return useQuery({ queryKey: memberKeys.all, queryFn: membersApi.list });
}

export function useJoinMember() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (input: NewMember) => membersApi.create(input),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: memberKeys.all }),
  });
}
