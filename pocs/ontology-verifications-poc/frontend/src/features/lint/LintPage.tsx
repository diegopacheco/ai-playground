import { useQuery } from "@tanstack/react-query";
import { useGateApi } from "../../api/gateApi";
import type { LintResult } from "../../api/types";
import { LoadError, Pill, Skeleton } from "../../components/Feedback";

const lintKeys = { all: ["lint"] } as const;

export function LintPage() {
  const api = useGateApi();
  const lint = useQuery({ queryKey: lintKeys.all, queryFn: api.lint });
  return (
    <section className="panel">
      <header className="panel-head">
        <h2>Ontology lint</h2>
        <p>{lint.data ? headline(lint.data) : "Checks on the ontology itself"}</p>
        <button type="button" disabled={lint.isFetching} onClick={() => void lint.refetch()}>
          {lint.isFetching ? "Checking" : "Lint again"}
        </button>
      </header>
      {lint.isPending && <Skeleton label="Linting the ontology" lines={8} />}
      {lint.error && <LoadError error={lint.error} retry={lint.refetch} />}
      <ul className="rules">
        {lint.data?.map((result) => (
          <LintLine key={result.check} result={result} />
        ))}
      </ul>
    </section>
  );
}

function LintLine({ result }: { readonly result: LintResult }) {
  const passed = isPassed(result);
  return (
    <li className={passed ? "passed" : "broken"}>
      <Pill tone={passed ? "pass" : "block"}>{passed ? "Pass" : "Fail"}</Pill>
      <div>
        <strong>{result.description}</strong>
        <p>{result.checked === 0 ? "Nothing was checked, so this does not pass" : `${result.checked} checked`}</p>
        {result.problems.map((problem) => (
          <p key={`${problem.subject} ${problem.message}`} className="problem">
            <code>{problem.subject}</code> {problem.message}
          </p>
        ))}
        <code>{result.check}</code>
      </div>
    </li>
  );
}

function isPassed(result: LintResult): boolean {
  return result.checked > 0 && result.problems.length === 0;
}

function headline(results: readonly LintResult[]): string {
  return `${results.filter(isPassed).length} of ${results.length} checks passed`;
}
