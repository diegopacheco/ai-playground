import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { booksApi } from "./api";
import type { NewBook } from "./types";

export const bookKeys = { all: ["books"] as const };

export function useBooks() {
  return useQuery({ queryKey: bookKeys.all, queryFn: booksApi.list });
}

export function useAddBook() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (input: NewBook) => booksApi.create(input),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: bookKeys.all }),
  });
}
