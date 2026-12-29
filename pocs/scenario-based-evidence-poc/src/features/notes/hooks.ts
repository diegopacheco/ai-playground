import { type QueryClient, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { notesApi } from "./api.ts";
import { sortNotes } from "./note.ts";
import { announceChange, onOtherTabChange } from "./tabs.ts";
import type { NoteDraft } from "./types.ts";

const noteKeys = { all: ["notes"] as const };

export function syncTabs(queryClient: QueryClient): void {
  onOtherTabChange(() => void queryClient.invalidateQueries({ queryKey: noteKeys.all }));
}

export function useNotes() {
  return useQuery({ queryKey: noteKeys.all, queryFn: notesApi.list, select: sortNotes });
}

function useNoteMutation<Input, Output>(mutationFn: (input: Input) => Promise<Output>) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn,
    onSuccess: () => {
      announceChange();
      void queryClient.invalidateQueries({ queryKey: noteKeys.all });
    },
  });
}

export const useCreateNote = () => useNoteMutation(notesApi.create);
export const useDeleteNote = () => useNoteMutation(notesApi.remove);
export const useRestoreNote = () => useNoteMutation(notesApi.put);
export const useImportNotes = () => useNoteMutation(notesApi.importAll);
export const useSaveDraft = (id: string) => useNoteMutation(({ draft, now }: { readonly draft: NoteDraft; readonly now: number }) => notesApi.saveDraft(id, draft, now));
export const useSetPinned = (id: string) => useNoteMutation((pinned: boolean) => notesApi.setPinned(id, pinned));
