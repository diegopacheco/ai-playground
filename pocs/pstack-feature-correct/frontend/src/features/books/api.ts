import { http } from "../../shared/http";
import { list } from "../../shared/parse";
import { type NewBook, parseBook } from "./types";

export const booksApi = {
  list: () => http.get("/books", (raw) => list(raw, parseBook)),
  create: (input: NewBook) => http.post("/books", input, parseBook),
};
