import { LoadError, Skeleton } from "../../components/Feedback";
import { useDecisions, useReset, useScenarios, useShop, useSubmit } from "./hooks";
import { ProposalEditor } from "./ProposalEditor";
import { DecisionsTable, OrdersTable } from "./ShopTables";
import { VerdictPanel } from "./VerdictPanel";

export function ActionsPage() {
  const shop = useShop();
  const decisions = useDecisions();
  const scenarios = useScenarios();
  const submit = useSubmit();
  const reset = useReset();
  const startOver = () => {
    submit.reset();
    reset.mutate();
  };

  return (
    <>
      <div className="split">
        <ProposalEditor scenarios={scenarios.data ?? []} busy={submit.isPending} onSubmit={submit.mutate} />
        <VerdictPanel
          decision={submit.data}
          error={submit.error}
          busy={submit.isPending}
          mode={submit.variables?.mode}
        />
      </div>
      <section className="panel">
        <header className="panel-head">
          <h2>The shop right now</h2>
          {shop.data && (
            <p>
              Refunds above <strong>{shop.data.refundLimit}</strong> need a person
            </p>
          )}
          <button type="button" onClick={startOver} disabled={reset.isPending}>
            Reset the shop
          </button>
        </header>
        {shop.isPending && <Skeleton label="Loading orders" lines={5} />}
        {shop.error && <LoadError error={shop.error} retry={shop.refetch} />}
        {shop.data && <OrdersTable data={shop.data.orders} />}
      </section>
      <section className="panel">
        <h2>Decision log</h2>
        {decisions.data && <DecisionsTable data={decisions.data} />}
      </section>
    </>
  );
}
