import { useForm } from "@tanstack/react-form";
import { Link } from "@tanstack/react-router";
import { ErrorNote } from "../../../shared/components/ErrorNote";
import { Page } from "../../../shared/components/Page";
import { useVersions } from "../../versions/hooks";
import type { PolicyVersion } from "../../versions/types";
import { hardLimitHit, pointsLost, whoDecided } from "../explain";
import { useApplication, useReview } from "../hooks";
import { type Application, money } from "../types";
import { reviewReasonRule } from "../validation";
import { StatusBadge } from "./StatusBadge";

type Meta = { readonly action: "approve" | "reject" };

function ReviewForm({ app }: { readonly app: Application }) {
  const review = useReview();
  const form = useForm({
    defaultValues: { reason: "" },
    onSubmitMeta: { action: "approve" } as Meta,
    onSubmit: ({ value, meta }) => review.mutate({ id: app.id, action: meta.action, reason: value.reason.trim() }),
  });
  return (
    <section className="panel" aria-label="Review">
      <h2>Your decision</h2>
      <form.Field
        name="reason"
        validators={{ onChange: ({ value }) => reviewReasonRule(value), onSubmit: ({ value }) => reviewReasonRule(value) }}
        children={(f) => (
          <label className="field wide">
            <span>Why do you approve or reject? This is saved with the decision.</span>
            <textarea rows={3} value={f.state.value} onChange={(e) => f.handleChange(e.target.value)} onBlur={f.handleBlur} placeholder="Pay stubs checked, income is stable for 4 years" />
            {f.state.meta.isTouched && f.state.meta.errors.length > 0 && <span className="invalid">{f.state.meta.errors.join(", ")}</span>}
          </label>
        )}
      />
      <div className="actions">
        <button type="button" disabled={review.isPending} onClick={() => void form.handleSubmit({ action: "approve" })}>
          Approve
        </button>
        <button type="button" className="ghost" disabled={review.isPending} onClick={() => void form.handleSubmit({ action: "reject" })}>
          Reject
        </button>
      </div>
      <ErrorNote error={review.error} />
    </section>
  );
}

function Numbers({ app }: { readonly app: Application }) {
  const gross = app.annualIncome + (app.coBorrowerIncome ?? 0);
  const rows: readonly (readonly [string, string])[] = [
    ["Applicant yearly income", money(app.annualIncome)],
    ["Co-borrower", app.coBorrowerName ? `${app.coBorrowerName}, ${money(app.coBorrowerIncome ?? 0)} a year` : "none"],
    ["Household yearly income", money(gross)],
    [`${app.state} income tax`, `${app.stateTaxPercent}%`],
    ["Monthly income after tax", money(app.netMonthlyIncome)],
    ["Loan", `${money(app.amount)} for ${app.termMonths} months at ${app.annualRatePercent}% (terms ${app.termsVersion})`],
    ["Monthly payment", money(app.monthlyPayment)],
    ["Payment share of income", `${app.paymentSharePercent}%`],
    ["Other monthly debts", money(app.monthlyDebts)],
    ["All debts share of income", `${app.debtToIncomePercent}%`],
    ["Credit score", String(app.creditScore)],
    ["Years at current job", String(app.yearsEmployed)],
  ];
  return (
    <table className="table facts" aria-label="Numbers">
      <tbody>
        {rows.map(([k, v]) => (
          <tr key={k}>
            <th>{k}</th>
            <td>{v}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function Explanation({ app, policy }: { readonly app: Application; readonly policy: PolicyVersion | undefined }) {
  const lost = pointsLost(app.factors);
  return (
    <>
      <section className="panel" aria-label="Why">
        <h2>
          Why: <StatusBadge status={app.status} />
        </h2>
        <p>
          <strong>{app.reason}.</strong>
        </p>
        {policy && hardLimitHit(app, policy) && (
          <p className="error">
            The payment takes {app.paymentSharePercent}% of income after tax. Policy {policy.version} never lends above {policy.maxPaymentSharePercent}%, so the score below did not count.
          </p>
        )}
        {policy && (
          <p className="hint">
            Policy {policy.version}: score {policy.approveFrom}+ approves, {policy.reviewFrom} to {policy.approveFrom - 1} goes to review, under {policy.reviewFrom} is denied.
          </p>
        )}
        <p>{whoDecided(app)}.</p>
        {app.reviewNote && (
          <blockquote className="note" aria-label="Reviewer reason">
            Reviewer reason: {app.reviewNote}
          </blockquote>
        )}
        {lost.length > 0 && (
          <>
            <h3>Where the score lost points</h3>
            <ol>
              {lost.map((l) => (
                <li key={l.factor.name}>
                  {l.factor.name}: lost {l.lost} of {l.factor.maxPoints}, {l.factor.detail}
                </li>
              ))}
            </ol>
          </>
        )}
      </section>
      <h2>Repayment score {app.score} of 100</h2>
      <table className="table" aria-label="Score factors">
        <thead>
          <tr>
            <th>Factor</th>
            <th>Points</th>
            <th>How it was scored</th>
          </tr>
        </thead>
        <tbody>
          {app.factors.map((f) => (
            <tr key={f.name}>
              <td>{f.name}</td>
              <td>
                <div className="meter" aria-label={`${f.points} of ${f.maxPoints}`}>
                  <span style={{ width: `${(f.points / f.maxPoints) * 100}%` }} />
                </div>
                {f.points} / {f.maxPoints}
              </td>
              <td>{f.detail}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

export function ApplicationDetailPage({ id }: { readonly id: number }) {
  const application = useApplication(id);
  const versions = useVersions();
  const app = application.data;
  const policy = versions.data?.policies.find((p) => p.version === app?.policyVersion);
  return (
    <Page title={app ? `Application #${app.id}: ${app.applicantName}` : `Application #${id}`} intro="Every number and rule that led to this decision.">
      <p>
        <Link to="/applications">Back to all applications</Link>
      </p>
      <ErrorNote error={application.error} />
      {!app && !application.error && <span className="skeleton" />}
      {app && (
        <div className="detail">
          <div>
            <Explanation app={app} policy={policy} />
            {app.status === "IN_REVIEW" && <ReviewForm app={app} />}
          </div>
          <Numbers app={app} />
        </div>
      )}
    </Page>
  );
}
