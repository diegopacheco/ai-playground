import { useForm } from "@tanstack/react-form";
import { ErrorNote } from "../../../shared/components/ErrorNote";
import { Page } from "../../../shared/components/Page";
import { useSwitchVersions, useVersions } from "../hooks";
import type { Versions } from "../types";

type SwitchMutation = ReturnType<typeof useSwitchVersions>;

function SwitchForm({ versions, switchTo }: { readonly versions: Versions; readonly switchTo: SwitchMutation }) {
  const form = useForm({
    defaultValues: { policyVersion: versions.activePolicy, termsVersion: versions.activeTerms },
    onSubmit: ({ value }) => switchTo.mutate(value),
  });
  return (
    <>
      <form
        className="form"
        aria-label="Switch versions"
        onSubmit={(e) => {
          e.preventDefault();
          void form.handleSubmit();
        }}
      >
        <form.Field
          name="policyVersion"
          children={(f) => (
            <label className="field">
              <span>Policy</span>
              <select value={f.state.value} onChange={(e) => f.handleChange(e.target.value)}>
                {versions.policies.map((p) => (
                  <option key={p.version} value={p.version}>
                    {p.version}: {p.name}
                  </option>
                ))}
              </select>
            </label>
          )}
        />
        <form.Field
          name="termsVersion"
          children={(f) => (
            <label className="field">
              <span>Terms</span>
              <select value={f.state.value} onChange={(e) => f.handleChange(e.target.value)}>
                {versions.terms.map((t) => (
                  <option key={t.version} value={t.version}>
                    {t.version}: {t.name}
                  </option>
                ))}
              </select>
            </label>
          )}
        />
        <button type="submit" disabled={switchTo.isPending}>
          Use these versions
        </button>
      </form>
    </>
  );
}

export function VersionsPage() {
  const versions = useVersions();
  const switchTo = useSwitchVersions();
  const v = versions.data;
  return (
    <Page
      title="Policy and terms"
      intro="Pick the policy and terms that decide new applications. Old applications keep the versions they were decided with."
    >
      <ErrorNote error={versions.error} />
      {!v && <span className="skeleton" />}
      {v && (
        <>
          <p>
            Active now: <span className="badge in_review">policy {v.activePolicy}</span>{" "}
            <span className="badge in_review">terms {v.activeTerms}</span>
          </p>
          <SwitchForm key={`${v.activePolicy}-${v.activeTerms}`} versions={v} switchTo={switchTo} />
          <ErrorNote error={switchTo.error} />
          {switchTo.isSuccess && (
            <p className="ok" role="status">
              New applications now use policy {switchTo.data.activePolicy} and terms {switchTo.data.activeTerms}.
            </p>
          )}
          <h2>Policies</h2>
          <table className="table" aria-label="Policies">
            <thead>
              <tr>
                <th>Version</th>
                <th>Payment limit</th>
                <th>Approve from score</th>
                <th>Review from score</th>
                <th>Description</th>
              </tr>
            </thead>
            <tbody>
              {v.policies.map((p) => (
                <tr key={p.version} className={p.version === v.activePolicy ? "current" : ""}>
                  <td>{p.version}</td>
                  <td>{p.maxPaymentSharePercent}% of income</td>
                  <td>{p.approveFrom}</td>
                  <td>{p.reviewFrom}</td>
                  <td>{p.name}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h2>Terms</h2>
          <table className="table" aria-label="Terms">
            <thead>
              <tr>
                <th>Version</th>
                <th>Rate</th>
                <th>Amount</th>
                <th>Months</th>
                <th>Description</th>
              </tr>
            </thead>
            <tbody>
              {v.terms.map((t) => (
                <tr key={t.version} className={t.version === v.activeTerms ? "current" : ""}>
                  <td>{t.version}</td>
                  <td>{t.annualRatePercent}% a year</td>
                  <td>
                    ${t.minAmount.toLocaleString("en-US")} to ${t.maxAmount.toLocaleString("en-US")}
                  </td>
                  <td>
                    {t.minTermMonths} to {t.maxTermMonths}
                  </td>
                  <td>{t.name}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </Page>
  );
}
