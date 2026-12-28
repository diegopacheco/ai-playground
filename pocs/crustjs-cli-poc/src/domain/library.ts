import { DuplicateSnippetError, SnippetNotFoundError } from "./errors.ts";
import { matches, type Snippet, type SnippetFilter } from "./snippet.ts";

export interface SnippetStorage {
  read(): Promise<readonly Snippet[]>;
  update(change: (current: readonly Snippet[]) => readonly Snippet[]): Promise<void>;
}

export class SnippetLibrary {
  constructor(private readonly storage: SnippetStorage) {}

  async list(filter: SnippetFilter = {}): Promise<Snippet[]> {
    const found = (await this.storage.read()).filter((snippet) => matches(snippet, filter));
    return found.toSorted((a, b) => a.name.localeCompare(b.name));
  }

  async get(name: string): Promise<Snippet> {
    return requireSnippet(await this.storage.read(), name);
  }

  async add(snippet: Snippet): Promise<Snippet> {
    await this.storage.update((current) => {
      if (current.some(({ name }) => name === snippet.name)) {
        throw new DuplicateSnippetError(snippet.name);
      }
      return [...current, snippet];
    });
    return snippet;
  }

  async remove(name: string): Promise<void> {
    await this.storage.update((current) => {
      requireSnippet(current, name);
      return current.filter((snippet) => snippet.name !== name);
    });
  }
}

function requireSnippet(snippets: readonly Snippet[], name: string): Snippet {
  const found = snippets.find((snippet) => snippet.name === name);
  if (!found) {
    throw new SnippetNotFoundError(name);
  }
  return found;
}
