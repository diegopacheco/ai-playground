import { num, object, text } from "../../shared/parse";

export type Book = { readonly id: number; readonly isbn: string; readonly title: string; readonly author: string };
export type NewBook = { readonly isbn: string; readonly title: string; readonly author: string };

export function parseBook(raw: unknown): Book {
  const o = object(raw);
  return { id: num(o, "id"), isbn: text(o, "isbn"), title: text(o, "title"), author: text(o, "author") };
}
