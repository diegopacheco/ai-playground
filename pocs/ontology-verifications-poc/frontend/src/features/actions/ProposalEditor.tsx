import { useForm, useStore } from "@tanstack/react-form";
import type { Kind, Scenario } from "../../api/types";
import type { Submission } from "./hooks";
import { EMPTY_FORM, KINDS, type ProposalForm, toForm, toProposal } from "./proposal";

type Field = Exclude<keyof ProposalForm, "kind">;
type FieldSpec = { readonly name: Field; readonly label: string; readonly options?: readonly string[] };

const PEOPLE = ["ana", "bruno", "carla"];
const AGENTS = ["refund-agent", "fulfilment-agent", "planner-agent", "dana"];
const ORDERS = ["O-1001", "O-1002", "O-1003", "O-1004", "O-1005"];
const STATUSES = ["OrderProcessing", "OrderInTransit", "OrderDelivered", "OrderCancelled", "OrderReturned"];

const ORDER: FieldSpec = { name: "order", label: "Order", options: ORDERS };
const SIGNED: readonly FieldSpec[] = [
  { name: "proposer", label: "Proposed by", options: AGENTS },
  { name: "approver", label: "Approved by (optional)", options: ["dana"] },
];
const FIELDS: Record<Kind, readonly FieldSpec[]> = {
  refund: [
    ORDER,
    { name: "amount", label: "Amount" },
    { name: "currency", label: "Currency" },
    { name: "recipient", label: "Pay to", options: PEOPLE },
  ],
  change_status: [ORDER, { name: "status", label: "New status", options: STATUSES }],
  change_limit: [{ name: "limit", label: "New limit" }],
};

type Props = {
  readonly scenarios: readonly Scenario[];
  readonly busy: boolean;
  readonly onSubmit: (submission: Submission) => void;
};

export function ProposalEditor({ scenarios, busy, onSubmit }: Props) {
  const form = useForm({ defaultValues: EMPTY_FORM });
  const kind = useStore(form.store, (state) => state.values.kind);
  const submit = (mode: Submission["mode"]) => onSubmit({ proposal: toProposal(form.state.values), mode });
  const load = (id: string) => {
    const scenario = scenarios.find((item) => item.id === id);
    if (scenario) form.reset(toForm(scenario.proposal), { keepDefaultValues: true });
  };

  return (
    <form
      className="panel editor"
      onSubmit={(event) => {
        event.preventDefault();
        submit("verify");
      }}
    >
      <h2>What the agent wants to do</h2>
      <label className="field wide">
        <span>Start from a scenario</span>
        <select defaultValue="" onChange={(event) => load(event.target.value)}>
          <option value="">Write my own</option>
          {scenarios.map((scenario) => (
            <option key={scenario.id} value={scenario.id}>
              {scenario.title}
            </option>
          ))}
        </select>
      </label>
      <fieldset className="kinds">
        <legend>Action</legend>
        {KINDS.map((item) => (
          <label key={item.kind}>
            <input
              type="radio"
              name="kind"
              checked={kind === item.kind}
              onChange={() => form.setFieldValue("kind", item.kind)}
            />
            <span>{item.label}</span>
          </label>
        ))}
      </fieldset>
      <div className="fields">
        {[...FIELDS[kind], ...SIGNED].map((spec) => (
          <form.Field key={spec.name} name={spec.name}>
            {(field) => (
              <label className="field">
                <span>{spec.label}</span>
                <input
                  value={field.state.value}
                  list={spec.options ? `${spec.name}-options` : undefined}
                  autoComplete="off"
                  onChange={(event) => field.handleChange(event.target.value)}
                />
                {spec.options && (
                  <datalist id={`${spec.name}-options`}>
                    {spec.options.map((option) => (
                      <option key={option} value={option} />
                    ))}
                  </datalist>
                )}
              </label>
            )}
          </form.Field>
        ))}
      </div>
      <div className="buttons">
        <button type="submit" disabled={busy}>
          Check only
        </button>
        <button type="button" className="primary" disabled={busy} onClick={() => submit("execute")}>
          Check, then run
        </button>
      </div>
    </form>
  );
}
