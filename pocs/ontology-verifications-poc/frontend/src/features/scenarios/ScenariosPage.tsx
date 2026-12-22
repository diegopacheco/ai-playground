import { useMutation } from "@tanstack/react-query";
import { createColumnHelper } from "@tanstack/react-table";
import { useGateApi } from "../../api/gateApi";
import type { ScenarioResult } from "../../api/types";
import { DataTable, plainFeatures } from "../../components/DataTable";
import { LoadError, Pill, Skeleton } from "../../components/Feedback";
import { summary } from "../actions/proposal";

const helper = createColumnHelper<typeof plainFeatures, ScenarioResult>();
const columns = helper.columns([
  helper.accessor((result) => result.scenario.title, { id: "title", header: "Scenario" }),
  helper.accessor((result) => summary(result.scenario.proposal), { id: "action", header: "Action" }),
  helper.accessor((result) => answer(result.scenario.violates), { id: "expected", header: "Expected" }),
  helper.accessor((result) => answer(broken(result)), { id: "actual", header: "Gate answer" }),
  helper.accessor("asExpected", {
    header: "Result",
    cell: ({ getValue }) => <Pill tone={getValue() ? "pass" : "block"}>{getValue() ? "Match" : "Mismatch"}</Pill>,
  }),
]);

export function ScenariosPage() {
  const api = useGateApi();
  const run = useMutation({ mutationFn: api.runScenarios });
  return (
    <section className="panel">
      <header className="panel-head">
        <h2>Scenarios</h2>
        <p>{headline(run.data)}</p>
        <button type="button" className="primary" disabled={run.isPending} onClick={() => run.mutate()}>
          {run.isPending ? "Running" : "Run all scenarios"}
        </button>
      </header>
      {run.isPending && <Skeleton label="Running all scenarios, this takes a few seconds" lines={12} />}
      {run.error && <LoadError error={run.error} retry={run.mutate} />}
      {run.isIdle && <p className="empty">No scenarios run yet. Each one starts from a fresh shop.</p>}
      {run.data && <DataTable caption="Scenario results" columns={columns} data={run.data} empty="No scenarios found" />}
    </section>
  );
}

function broken(result: ScenarioResult): readonly string[] {
  return result.verdict.rules.filter((rule) => !rule.passed).map((rule) => rule.rule);
}

function answer(rules: readonly string[]): string {
  return rules.length === 0 ? "Allowed" : `Blocked by ${rules.join(", ")}`;
}

function headline(results: readonly ScenarioResult[] | undefined): string {
  if (!results) return "The rules, tried against known good and bad actions";
  return `${results.filter((result) => result.asExpected).length} of ${results.length} answers match`;
}
