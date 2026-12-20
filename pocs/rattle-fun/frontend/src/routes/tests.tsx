import { createFileRoute } from "@tanstack/react-router";
import { ErrorPanel, RouteError } from "../shared/components/ErrorPanel";
import { Pill } from "../shared/components/Pill";
import { Skeleton } from "../shared/components/Skeleton";
import { useVariants } from "../features/variants/hooks";
import type { VariantResult } from "../features/variants/types";

export const Route = createFileRoute("/tests")({
  component: TestsPage,
  errorComponent: RouteError,
});

function VariantCard({ v }: { readonly v: VariantResult }) {
  const caught = v.refused && v.expectedBroken;
  return (
    <article className={`card variant ${caught ? "caught" : "missed"}`}>
      <header>
        <h3>{v.title}</h3>
        <Pill tone={caught ? "ok" : "bad"} text={caught ? "refused by AnTT" : "NOT caught"} />
      </header>
      <p>{v.bug}</p>
      <div className="diff" aria-label="the change made to Elevator.antt">
        <div className="minus">- {v.find}</div>
        <div className="plus">+ {v.replace}</div>
      </div>
      <p className="broken">
        Guarantee that must break: {v.mustBreak.map((m) => <code key={m}>{m}</code>)}
      </p>
      <p className="broken">
        No longer proved ({v.broken.length}): {v.broken.map((b) => <code key={b} className={v.mustBreak.includes(b) ? "hit" : ""}>{b}</code>)}
      </p>
      <details>
        <summary>First refusal from the checker ({v.ms} ms)</summary>
        <pre className="refusal">{v.firstError || "no message"}</pre>
      </details>
    </article>
  );
}

function TestsPage() {
  const { data, error, isPending } = useVariants();
  if (error) return <ErrorPanel error={error} />;
  if (isPending) return <Skeleton lines={10} label="Planting 5 bugs and asking AnTT to re-check each one" />;
  const caught = data.filter((v) => v.refused && v.expectedBroken).length;
  return (
    <div className="stack">
      <section className={`verdict ${caught === data.length && data.length > 0 ? "ok" : "bad"}`}>
        <strong>{caught} of {data.length} bugs caught</strong>
        <span>Each card copies the model, plants one bug, and re-runs the same proofs. A bug counts as caught only if AnTT refuses the file and the guarantee it violates is among the ones no longer proved.</span>
      </section>
      <div className="grid">
        {data.length === 0 ? <p className="empty">No variants are defined in antt/variants.json.</p> : data.map((v) => <VariantCard key={v.id} v={v} />)}
      </div>
    </div>
  );
}
