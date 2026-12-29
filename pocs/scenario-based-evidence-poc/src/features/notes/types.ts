export type NoteImage = {
  readonly id: string;
  readonly name: string;
  readonly dataUrl: string;
};

export type NoteDraft = {
  readonly title: string;
  readonly body: string;
  readonly images: readonly NoteImage[];
};

export type Note = NoteDraft & {
  readonly id: string;
  readonly pinned: boolean;
  readonly createdAt: number;
  readonly updatedAt: number;
};
