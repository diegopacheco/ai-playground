import { useForm } from "@tanstack/react-form";
import { columnHelper, DataTable } from "../../../shared/components/DataTable";
import { ErrorNote } from "../../../shared/components/ErrorNote";
import { Page } from "../../../shared/components/Page";
import { TextField } from "../../../shared/components/TextField";
import { useAddBook, useBooks } from "../hooks";
import type { Book } from "../types";

const col = columnHelper<Book>();
const columns = col.columns([
  col.accessor("id", { header: "ID" }),
  col.accessor("isbn", { header: "ISBN" }),
  col.accessor("title", { header: "Title" }),
  col.accessor("author", { header: "Author" }),
]);

export function BooksPage() {
  const books = useBooks();
  const add = useAddBook();
  const form = useForm({
    defaultValues: { isbn: "", title: "", author: "" },
    onSubmit: ({ value, formApi }) => add.mutate(value, { onSuccess: () => formApi.reset() }),
  });
  return (
    <Page title="Books" intro="Add a book to the catalog. The ISBN must be 13 digits with a valid check digit.">
      <form
        className="form"
        aria-label="Add a book"
        onSubmit={(e) => {
          e.preventDefault();
          void form.handleSubmit();
        }}
      >
        <form.Field name="isbn" children={(f) => <TextField label="ISBN" placeholder="9780134685991" value={f.state.value} onChange={f.handleChange} onBlur={f.handleBlur} />} />
        <form.Field name="title" children={(f) => <TextField label="Title" value={f.state.value} onChange={f.handleChange} onBlur={f.handleBlur} />} />
        <form.Field name="author" children={(f) => <TextField label="Author" value={f.state.value} onChange={f.handleChange} onBlur={f.handleBlur} />} />
        <button type="submit" disabled={add.isPending}>
          Add book
        </button>
      </form>
      <ErrorNote error={add.error} />
      <DataTable label="Books" rows={books.data} columns={columns} loading={books.isPending} empty="No books yet" />
    </Page>
  );
}
