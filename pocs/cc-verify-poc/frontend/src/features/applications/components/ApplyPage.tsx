import { useForm } from "@tanstack/react-form";
import { Link } from "@tanstack/react-router";
import { ErrorNote } from "../../../shared/components/ErrorNote";
import { Page } from "../../../shared/components/Page";
import { useStates } from "../../states/hooks";
import type { UsState } from "../../states/types";
import { useVersions } from "../../versions/hooks";
import { type Active, activeOf } from "../../versions/types";
import { useSubmitApplication } from "../hooks";
import { type Application, money } from "../types";
import { type FormValues, rulesFor, type TextField, toNewApplication } from "../validation";
import { StatusBadge } from "./StatusBadge";

const EMPTY: FormValues = {
  applicantName: "",
  email: "",
  state: "",
  annualIncome: "",
  amount: "",
  termMonths: "36",
  creditScore: "",
  monthlyDebts: "0",
  yearsEmployed: "",
  hasCoBorrower: false,
  coBorrowerName: "",
  coBorrowerIncome: "",
};

type InputSpec = { readonly name: Exclude<TextField, "state">; readonly label: string; readonly placeholder: string; readonly type: "text" | "email" | "number" };

const MAIN: readonly InputSpec[] = [
  { name: "applicantName", label: "Full name", placeholder: "Ana Silva", type: "text" },
  { name: "email", label: "Email", placeholder: "ana@mail.com", type: "email" },
  { name: "annualIncome", label: "Yearly income before tax (USD)", placeholder: "60000", type: "number" },
  { name: "amount", label: "Amount to borrow (USD)", placeholder: "10000", type: "number" },
  { name: "termMonths", label: "Term (months)", placeholder: "36", type: "number" },
  { name: "creditScore", label: "Credit score", placeholder: "720", type: "number" },
  { name: "monthlyDebts", label: "Other monthly debts (USD)", placeholder: "0", type: "number" },
  { name: "yearsEmployed", label: "Years at current job", placeholder: "3", type: "number" },
];

const PARTNER: readonly InputSpec[] = [
  { name: "coBorrowerName", label: "Co-borrower name", placeholder: "Bo Lee", type: "text" },
  { name: "coBorrowerIncome", label: "Co-borrower yearly income (USD)", placeholder: "40000", type: "number" },
];

function Result({ app }: { readonly app: Application }) {
  return (
    <div className="result" role="status" aria-label="Decision">
      <h2>
        Application #{app.id} <StatusBadge status={app.status} />
      </h2>
      <p>
        Repayment score <strong>{app.score} of 100</strong>. Monthly payment <strong className="money">{money(app.monthlyPayment)}</strong> for{" "}
        {app.termMonths} months at {app.annualRatePercent}% a year.
      </p>
      <p>{app.reason}.</p>
      <p>
        <Link to="/review/$applicationId" params={{ applicationId: String(app.id) }}>
          See why
        </Link>
      </p>
    </div>
  );
}

function ApplyForm({ active, states }: { readonly active: Active; readonly states: readonly UsState[] }) {
  const submit = useSubmitApplication();
  const rules = rulesFor(active.terms);
  const form = useForm({ defaultValues: EMPTY, onSubmit: ({ value }) => submit.mutate(toNewApplication(value)) });
  const input = (spec: InputSpec) => (
    <form.Field
      key={spec.name}
      name={spec.name}
      validators={{ onChange: ({ value }) => rules[spec.name](value), onSubmit: ({ value }) => rules[spec.name](value) }}
      children={(field) => (
        <label className="field">
          <span>{spec.label}</span>
          <input
            type={spec.type}
            value={field.state.value}
            placeholder={spec.placeholder}
            onChange={(e) => field.handleChange(e.target.value)}
            onBlur={field.handleBlur}
            aria-invalid={field.state.meta.errors.length > 0}
          />
          {field.state.meta.isTouched && field.state.meta.errors.length > 0 && <span className="invalid">{field.state.meta.errors.join(", ")}</span>}
        </label>
      )}
    />
  );
  return (
    <>
      <form
        className="form"
        aria-label="Loan application"
        noValidate
        onSubmit={(e) => {
          e.preventDefault();
          void form.handleSubmit();
        }}
      >
        {MAIN.slice(0, 2).map(input)}
        <form.Field
          name="state"
          validators={{ onChange: ({ value }) => rules.state(value), onSubmit: ({ value }) => rules.state(value) }}
          children={(field) => (
            <label className="field">
              <span>State you live in</span>
              <select value={field.state.value} onChange={(e) => field.handleChange(e.target.value)} onBlur={field.handleBlur}>
                <option value="">Pick a state</option>
                {states.map((s) => (
                  <option key={s.code} value={s.code}>
                    {s.name} ({s.ratePercent}% income tax)
                  </option>
                ))}
              </select>
              {field.state.meta.isTouched && field.state.meta.errors.length > 0 && <span className="invalid">{field.state.meta.errors.join(", ")}</span>}
            </label>
          )}
        />
        {MAIN.slice(2).map(input)}
        <form.Field
          name="hasCoBorrower"
          children={(field) => (
            <div className="co-borrower">
              <label className="check">
                <input type="checkbox" checked={field.state.value} onChange={(e) => field.handleChange(e.target.checked)} />
                Add a co-borrower who shares the debt
              </label>
              {field.state.value && <div className="row">{PARTNER.map(input)}</div>}
            </div>
          )}
        />
        <button type="submit" disabled={submit.isPending}>
          {submit.isPending ? "Checking..." : "Get my decision"}
        </button>
      </form>
      <p className="hint">
        Terms {active.terms.version}: {active.terms.name}. Policy {active.policy.version}: score {active.policy.approveFrom} or more is approved,{" "}
        {active.policy.reviewFrom} to {active.policy.approveFrom - 1} goes to a reviewer, and a payment over {active.policy.maxPaymentSharePercent}% of
        income after state tax is denied.
      </p>
      <ErrorNote error={submit.error} />
      {submit.data && <Result app={submit.data} />}
    </>
  );
}

export function ApplyPage() {
  const versions = useVersions();
  const states = useStates();
  const ready = versions.data && states.data;
  return (
    <Page title="Apply for a loan" intro="Tell us about you and the loan. You get an answer right away.">
      <ErrorNote error={versions.error ?? states.error} />
      {!ready && <div className="form skeleton-form" aria-busy="true"><span className="skeleton" /><span className="skeleton" /></div>}
      {versions.data && states.data && (
        <ApplyForm key={`${versions.data.activePolicy}-${versions.data.activeTerms}`} active={activeOf(versions.data)} states={states.data} />
      )}
    </Page>
  );
}
