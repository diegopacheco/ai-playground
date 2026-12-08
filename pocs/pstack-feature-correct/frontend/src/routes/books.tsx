import { createFileRoute } from "@tanstack/react-router";
import { BooksPage } from "../features/books/components/BooksPage";

export const Route = createFileRoute("/books")({ component: BooksPage });
