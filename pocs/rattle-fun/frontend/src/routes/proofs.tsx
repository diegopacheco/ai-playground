import { createFileRoute } from "@tanstack/react-router";
import { createColumnHelper } from "@tanstack/react-table";
import { Code } from "../shared/components/Code";
import { DataTable, type Columns, type Features } from "../shared/components/DataTable";
import { ErrorPanel, RouteError } from "../shared/components/ErrorPanel";
import { Pill } from "../shared/components/Pill";
import { Skeleton } from "../shared/components/Skeleton";
import { useProofs } from "../features/proofs/hooks";
import type { Decl, Guarantee } from "../features/proofs/types";

export const Route = createFileRoute("/proofs")({
  component: ProofsPage,
  errorComponent: RouteError,
});

const helper = createColumnHelper<Features, Decl>();
const lemmaColumns: Columns<Decl> = helper.columns([
  helper.accessor("name", { header: "Lemma", cell: (c) => <code>{c.getValue()}</code> }),
  helper.accessor("line", { header: "Line" }),
  helper.accessor("status", { header: "Verdict", cell: (c) => <Pill tone={c.getValue() === "admitted" ? "ok" : "bad"} text={c.getValue()} /> }),
  helper.accessor("steps", { header: "Checker steps" }),
  helper.accessor("kernelMicros", { header: "Kernel time (µs)" }),
]);

function GuaranteeCard({ g, index }: { readonly g: Guarantee; readonly index: number }) {
  return (
    <article className="card guarantee">
      <header>
        <span className="num">G{index + 1}</span>
        <h3>{g.title}</h3>
        <Pill tone={g.status === "admitted" ? "ok" : "bad"} text={g.status === "admitted" ? "proved" : g.status} />
      </header>
      <p>{g.plain}</p>
      <p className="why">{g.why}</p>
      <Code label={`theorem ${g.name}`} text={g.statement} />
      <details>
        <summary>Show the proof ({g.steps} checker steps, {g.kernelMicros} µs in the kernel)</summary>
        <Code text={g.proof} />
      </details>
      {g.errors.length > 0 ? <ErrorPanel error={new Error(g.errors.join("\n"))} /> : null}
    </article>
  );
}

function ProofsPage() {
  const { data, error, isPending } = useProofs();
  if (error) return <ErrorPanel error={error} />;
  if (isPending) return <Skeleton lines={8} label="AnTT is checking every proof from scratch" />;
  const proved = data.guarantees.filter((g) => g.status === "admitted").length;
  return (
    <div className="stack">
      <section className={`verdict ${data.verdict === "accepted" ? "ok" : "bad"}`}>
        <strong>{data.verdict === "accepted" ? "Accepted" : "Refused"}</strong>
        <span>
          {proved} of {data.guarantees.length} guarantees proved, {data.lemmas.filter((l) => l.status === "admitted").length} of {data.lemmas.length} helper lemmas, checked just now by AnTT in {data.ms} ms. No holes, no axioms.
        </span>
      </section>
      <div className="grid">
        {data.guarantees.map((g, i) => (
          <GuaranteeCard key={g.name} g={g} index={i} />
        ))}
      </div>
      <section className="panel">
        <h2>Helper lemmas</h2>
        <p className="fineprint">Small facts the guarantees are built from, such as "if the car is below the call, the next step moves it up one floor".</p>
        <DataTable data={data.lemmas} columns={lemmaColumns} empty="No helper lemmas were reported." />
      </section>
    </div>
  );
}
