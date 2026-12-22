import type { ReactNode } from "react";
import type { Decision, RuleResult } from "../../api/types";
import { Pill } from "../../components/Feedback";
import type { Submission } from "./hooks";
import { summary } from "./proposal";

type Props = {
  readonly decision: Decision | undefined;
  readonly error: Error | null;
  readonly busy: boolean;
  readonly mode: Submission["mode"] | undefined;
};

export function VerdictPanel({ decision, error, busy, mode }: Props) {
  return (
    <section className="panel verdict" aria-live="polite" aria-busy={busy}>
      <h2>What the gate answers</h2>
      <Answer decision={decision} error={error} busy={busy} mode={mode} />
    </section>
  );
}

function Answer({ decision, error, busy, mode }: Props) {
  if (busy) return <p className="headline idle">Checking against the ontology</p>;
  if (error) return <Refused message={error.message} />;
  if (!decision) {
    return <p className="empty">No action checked yet. Pick a scenario and press "Check only".</p>;
  }
  return <Decided decision={decision} mode={mode} />;
}

function Refused({ message }: { readonly message: string }) {
  return (
    <>
      <p className="headline block">Stopped at the type check</p>
      <ol className="stages">
        <Stage title="Types" state="block">
          {message}
        </Stage>
        <Stage title="Ontology" state="idle">
          Not reached
        </Stage>
        <Stage title="Side effect" state="idle">
          Nothing changed
        </Stage>
      </ol>
    </>
  );
}

function Decided({ decision, mode }: { readonly decision: Decision; readonly mode: Submission["mode"] | undefined }) {
  const { verdict, executed, proposal } = decision;
  const broken = verdict.rules.filter((rule) => !rule.passed);
  return (
    <>
      <p className={`headline ${verdict.allowed ? "pass" : "block"}`}>{verdict.allowed ? "Allowed" : "Blocked"}</p>
      <p className="proposal">{summary(proposal)}</p>
      <ol className="stages">
        <Stage title="Types" state="pass">
          Every field has the right type
        </Stage>
        <Stage title="Ontology" state={verdict.allowed ? "pass" : "block"}>
          {verdict.rules.length - broken.length} of {verdict.rules.length} rules passed
        </Stage>
        <Stage title="Side effect" state={executed ? "pass" : "idle"}>
          {executed ? "The shop was changed" : idleReason(verdict.allowed, mode)}
        </Stage>
      </ol>
      <h3>Rules checked by SHACL</h3>
      <ul className="rules">
        {[...broken, ...verdict.rules.filter((rule) => rule.passed)].map((rule) => (
          <RuleLine key={rule.rule} rule={rule} />
        ))}
      </ul>
      <h3>Facts inferred by OWL</h3>
      <ul className="facts">
        {verdict.inferred.map((fact) => (
          <li key={`${fact.subject} ${fact.type}`}>
            <code>{fact.subject.replace("data:", "")}</code> is a <code className={vocabulary(fact.type)}>{fact.type}</code>
          </li>
        ))}
      </ul>
    </>
  );
}

function RuleLine({ rule }: { readonly rule: RuleResult }) {
  return (
    <li className={rule.passed ? "passed" : "broken"}>
      <Pill tone={rule.passed ? "pass" : "block"}>{rule.passed ? "Pass" : "Broken"}</Pill>
      <div>
        <strong>{rule.name}</strong>
        {rule.message && <p>{rule.message}</p>}
        <code>
          rule:{rule.rule}
          {rule.value && ` on ${rule.value}`}
        </code>
      </div>
    </li>
  );
}

type StageProps = { readonly title: string; readonly state: "pass" | "block" | "idle"; readonly children: ReactNode };

function Stage({ title, state, children }: StageProps) {
  return (
    <li className={state}>
      <strong>{title}</strong>
      <span>{children}</span>
    </li>
  );
}

function idleReason(allowed: boolean, mode: Submission["mode"] | undefined): string {
  return allowed && mode === "verify" ? "Check only, nothing changed" : "Nothing changed";
}

function vocabulary(type: string): string {
  return type.split(":")[0] ?? "";
}
