import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { notesApi } from "./api.ts";
import { sortNotes } from "./note.ts";
import type { NoteDraft } from "./types.ts";

const noteKeys = { all: ["notes"] as const };
const WRITE_ORDER = { id: "notes" };

export function useNotes() {
  return useQuery({ queryKey: noteKeys.all, queryFn: notesApi.list, select: sortNotes });
}

function useNoteMutation<Input, Output>(mutationFn: (input: Input) => Promise<Output>) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn,
    scope: WRITE_ORDER,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: noteKeys.all }),
  });
}

export const useCreateNote = () => useNoteMutation(notesApi.create);
export const useDeleteNote = () => useNoteMutation(notesApi.remove);
export const useRestoreNote = () => useNoteMutation(notesApi.put);
export const useImportNotes = () => useNoteMutation(notesApi.importAll);
export const useSaveDraft = (id: string) => useNoteMutation((draft: NoteDraft) => notesApi.saveDraft(id, draft));
export const useSetPinned = (id: string) => useNoteMutation((pinned: boolean) => notesApi.setPinned(id, pinned));
