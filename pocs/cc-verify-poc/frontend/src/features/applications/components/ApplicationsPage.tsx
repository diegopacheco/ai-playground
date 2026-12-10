import { useMemo } from "react";
import { columnHelper, DataTable } from "../../../shared/components/DataTable";
import { ErrorNote } from "../../../shared/components/ErrorNote";
import { Page } from "../../../shared/components/Page";
import { useApplications, useApprove, useReject } from "../hooks";
import { type Application, money } from "../types";
import { StatusBadge } from "./StatusBadge";

const col = columnHelper<Application>();

export function ApplicationsPage() {
  const applications = useApplications();
  const approve = useApprove();
  const reject = useReject();
  const approveOne = approve.mutate;
  const rejectOne = reject.mutate;
  const busy = approve.isPending || reject.isPending;
  const waiting = (applications.data ?? []).filter((a) => a.status === "IN_REVIEW").length;
  const columns = useMemo(
    () =>
      col.columns([
        col.accessor("id", { header: "ID" }),
        col.display({
          id: "applicant",
          header: "Applicant",
          cell: ({ row }) => (
            <>
              {row.original.applicantName}
              <div className="hint">{row.original.email}</div>
            </>
          ),
        }),
        col.display({ id: "amount", header: "Amount", cell: ({ row }) => <span className="money">{money(row.original.amount)}</span> }),
        col.display({ id: "term", header: "Term", cell: ({ row }) => `${row.original.termMonths} mo` }),
        col.display({ id: "payment", header: "Monthly", cell: ({ row }) => <span className="money">{money(row.original.monthlyPayment)}</span> }),
        col.display({ id: "income", header: "Yearly income", cell: ({ row }) => <span className="money">{money(row.original.annualIncome)}</span> }),
        col.display({
          id: "status",
          header: "Status",
          cell: ({ row }) => (
            <>
              <StatusBadge status={row.original.status} />
              <div className="hint">{row.original.reason}</div>
            </>
          ),
        }),
        col.display({
          id: "review",
          header: "Review",
          cell: ({ row }) =>
            row.original.status === "IN_REVIEW" ? (
              <div className="actions">
                <button type="button" className="small" disabled={busy} onClick={() => approveOne(row.original.id)} aria-label={`Approve application ${row.original.id}`}>
                  Approve
                </button>
                <button type="button" className="small ghost" disabled={busy} onClick={() => rejectOne(row.original.id)} aria-label={`Reject application ${row.original.id}`}>
                  Reject
                </button>
              </div>
            ) : (
              <span className="hint">decided</span>
            ),
        }),
      ]),
    [approveOne, rejectOne, busy],
  );
  return (
    <Page title="Applications" intro={`Every application, newest first. ${waiting} waiting for a reviewer.`}>
      <ErrorNote error={applications.error ?? approve.error ?? reject.error} />
      <DataTable label="Applications" rows={applications.data} columns={columns} loading={applications.isPending} empty="No applications yet" />
    </Page>
  );
}
