import { Link } from "@tanstack/react-router";
import { columnHelper, DataTable } from "../../../shared/components/DataTable";
import { ErrorNote } from "../../../shared/components/ErrorNote";
import { Page } from "../../../shared/components/Page";
import { useApplications } from "../hooks";
import { type Application, money } from "../types";
import { StatusBadge } from "./StatusBadge";

const col = columnHelper<Application>();

const columns = col.columns([
  col.accessor("id", { header: "ID" }),
  col.display({
    id: "applicant",
    header: "Applicant",
    cell: ({ row }) => (
      <>
        {row.original.applicantName}
        <div className="hint">{row.original.coBorrowerName ? `with ${row.original.coBorrowerName}` : row.original.email}</div>
      </>
    ),
  }),
  col.accessor("state", { header: "State" }),
  col.display({ id: "amount", header: "Amount", cell: ({ row }) => <span className="money">{money(row.original.amount)}</span> }),
  col.display({ id: "payment", header: "Monthly", cell: ({ row }) => <span className="money">{money(row.original.monthlyPayment)}</span> }),
  col.display({ id: "share", header: "Of income", cell: ({ row }) => `${row.original.paymentSharePercent}%` }),
  col.accessor("score", { header: "Score" }),
  col.display({ id: "status", header: "Status", cell: ({ row }) => <StatusBadge status={row.original.status} /> }),
  col.display({ id: "versions", header: "Versions", cell: ({ row }) => <span className="hint">{row.original.policyVersion} / {row.original.termsVersion}</span> }),
  col.display({
    id: "why",
    header: "",
    cell: ({ row }) => (
      <Link to="/review/$applicationId" params={{ applicationId: String(row.original.id) }} className={row.original.status === "IN_REVIEW" ? "button-link" : ""}>
        {row.original.status === "IN_REVIEW" ? "Review" : "Why"}
      </Link>
    ),
  }),
]);

export function ApplicationsPage() {
  const applications = useApplications();
  const waiting = (applications.data ?? []).filter((a) => a.status === "IN_REVIEW").length;
  return (
    <Page title="Applications" intro={`Every application, newest first. ${waiting} waiting for a reviewer. Open one to see why it got its decision.`}>
      <ErrorNote error={applications.error} />
      <DataTable label="Applications" rows={applications.data} columns={columns} loading={applications.isPending} empty="No applications yet" />
    </Page>
  );
}
