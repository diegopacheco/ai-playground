import { useForm } from "@tanstack/react-form";
import { Link } from "@tanstack/react-router";
import { ErrorNote } from "../../../shared/components/ErrorNote";
import { Page } from "../../../shared/components/Page";
import { useSubmitApplication } from "../hooks";
import { type Application, money } from "../types";
import { type FormValues, rules, toNewApplication } from "../validation";
import { StatusBadge } from "./StatusBadge";

const EMPTY: FormValues = { applicantName: "", email: "", annualIncome: "", amount: "", termMonths: "36" };

type FieldName = keyof FormValues;

const FIELDS: readonly { readonly name: FieldName; readonly label: string; readonly placeholder: string; readonly type: "text" | "email" | "number" }[] = [
  { name: "applicantName", label: "Full name", placeholder: "Ana Silva", type: "text" },
  { name: "email", label: "Email", placeholder: "ana@mail.com", type: "email" },
  { name: "annualIncome", label: "Yearly income (USD)", placeholder: "60000", type: "number" },
  { name: "amount", label: "Amount to borrow (USD)", placeholder: "10000", type: "number" },
  { name: "termMonths", label: "Term (months)", placeholder: "36", type: "number" },
];

function Result({ app }: { readonly app: Application }) {
  return (
    <div className="result" role="status" aria-label="Decision">
      <h2>
        Application #{app.id} <StatusBadge status={app.status} />
      </h2>
      <p>
        Monthly payment <strong className="money">{money(app.monthlyPayment)}</strong> for {app.termMonths} months at 9% a year.
      </p>
      <p>{app.reason}.</p>
      <p>
        <Link to="/applications">See all applications</Link>
      </p>
    </div>
  );
}

export function ApplyPage() {
  const submit = useSubmitApplication();
  const form = useForm({
    defaultValues: EMPTY,
    onSubmit: ({ value }) => submit.mutate(toNewApplication(value)),
  });
  return (
    <Page title="Apply for a loan" intro="Borrow $1,000 to $100,000 for 6 to 60 months at 9% a year. You get an answer right away.">
      <form
        className="form"
        aria-label="Loan application"
        noValidate
        onSubmit={(e) => {
          e.preventDefault();
          void form.handleSubmit();
        }}
      >
        {FIELDS.map((f) => (
          <form.Field
            key={f.name}
            name={f.name}
            validators={{ onChange: ({ value }) => rules[f.name](value), onSubmit: ({ value }) => rules[f.name](value) }}
            children={(field) => (
              <label className="field">
                <span>{f.label}</span>
                <input
                  type={f.type}
                  value={field.state.value}
                  placeholder={f.placeholder}
                  onChange={(e) => field.handleChange(e.target.value)}
                  onBlur={field.handleBlur}
                  aria-invalid={field.state.meta.errors.length > 0}
                />
                {field.state.meta.isTouched && field.state.meta.errors.length > 0 && <span className="invalid">{field.state.meta.errors.join(", ")}</span>}
              </label>
            )}
          />
        ))}
        <button type="submit" disabled={submit.isPending}>
          {submit.isPending ? "Checking..." : "Get my decision"}
        </button>
      </form>
      <p className="hint">Payment up to 30% of monthly income is approved. 30% to 45% goes to a reviewer. Over 45% is declined.</p>
      <ErrorNote error={submit.error} />
      {submit.data && <Result app={submit.data} />}
    </Page>
  );
}
