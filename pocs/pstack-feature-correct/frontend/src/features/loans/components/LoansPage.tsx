import { useForm } from "@tanstack/react-form";
import { useMemo } from "react";
import { columnHelper, DataTable } from "../../../shared/components/DataTable";
import { ErrorNote } from "../../../shared/components/ErrorNote";
import { Page } from "../../../shared/components/Page";
import { useBooks } from "../../books/hooks";
import { useMembers } from "../../members/hooks";
import { useGiveBack, useLend, useLoans } from "../hooks";
import type { Loan } from "../types";

const col = columnHelper<Loan>();

function day(iso: string | null): string {
  return iso ? iso.slice(0, 10) : "";
}

export function LoansPage() {
  const loans = useLoans();
  const books = useBooks();
  const members = useMembers();
  const lend = useLend();
  const giveBack = useGiveBack();
  const onLoan = new Set((loans.data ?? []).filter((l) => l.active).map((l) => l.bookId));
  const giveBackLoan = giveBack.mutate;
  const columns = useMemo(() => {
    const titleOf = (id: number) => books.data?.find((b) => b.id === id)?.title ?? `#${id}`;
    const nameOf = (id: number) => members.data?.find((m) => m.id === id)?.name ?? `#${id}`;
    return col.columns([
    col.accessor("id", { header: "ID" }),
    col.display({ id: "book", header: "Book", cell: ({ row }) => titleOf(row.original.bookId) }),
    col.display({ id: "member", header: "Member", cell: ({ row }) => nameOf(row.original.memberId) }),
    col.display({ id: "loaned", header: "Loaned", cell: ({ row }) => day(row.original.loanedAt) }),
    col.display({ id: "due", header: "Due", cell: ({ row }) => day(row.original.dueAt) }),
    col.display({
      id: "status",
      header: "Status",
      cell: ({ row }) =>
        row.original.active ? (
          <button type="button" className="small" onClick={() => giveBackLoan(row.original.id)} aria-label={`Return loan ${row.original.id}`}>
            Return book
          </button>
        ) : (
          <span className="badge done">returned {day(row.original.returnedAt)}</span>
        ),
    }),
  ]);
  }, [books.data, members.data, giveBackLoan]);
  const form = useForm({
    defaultValues: { bookId: "", memberId: "" },
    onSubmit: ({ value, formApi }) =>
      lend.mutate({ bookId: Number(value.bookId), memberId: Number(value.memberId) }, { onSuccess: () => formApi.reset() }),
  });
  return (
    <Page title="Loans" intro="Lend a book to a member for 14 days. A member holds at most 3 books and a book has one active loan.">
      <form
        className="form"
        aria-label="Lend a book"
        onSubmit={(e) => {
          e.preventDefault();
          void form.handleSubmit();
        }}
      >
        <form.Field
          name="memberId"
          children={(f) => (
            <label className="field">
              <span>Member</span>
              <select value={f.state.value} onChange={(e) => f.handleChange(e.target.value)}>
                <option value="">Pick a member</option>
                {(members.data ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
            </label>
          )}
        />
        <form.Field
          name="bookId"
          children={(f) => (
            <label className="field">
              <span>Book</span>
              <select value={f.state.value} onChange={(e) => f.handleChange(e.target.value)}>
                <option value="">Pick a book</option>
                {(books.data ?? []).map((b) => (
                  <option key={b.id} value={b.id}>
                    {b.title}
                    {onLoan.has(b.id) ? " (on loan)" : ""}
                  </option>
                ))}
              </select>
            </label>
          )}
        />
        <button type="submit" disabled={lend.isPending}>
          Lend book
        </button>
      </form>
      <ErrorNote error={lend.error ?? giveBack.error} />
      <DataTable label="Loans" rows={loans.data} columns={columns} loading={loans.isPending} empty="No loans yet" />
    </Page>
  );
}
