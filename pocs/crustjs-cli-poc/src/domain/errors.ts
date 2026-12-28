export class SnippetNotFoundError extends Error {
  override readonly name = "SnippetNotFoundError";
  readonly code = "SNIPPET_NOT_FOUND";

  constructor(snippet: string) {
    super(`No snippet named "${snippet}".`);
  }
}

export class DuplicateSnippetError extends Error {
  override readonly name = "DuplicateSnippetError";
  readonly code = "DUPLICATE_SNIPPET";

  constructor(snippet: string) {
    super(`A snippet named "${snippet}" already exists. Nothing was changed.`);
  }
}

export class PlaceholderError extends Error {
  override readonly name = "PlaceholderError";
  readonly code = "PLACEHOLDER_MISMATCH";
}
