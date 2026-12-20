import { createFileRoute } from "@tanstack/react-router";
import { Code } from "../shared/components/Code";
import { ErrorPanel, RouteError } from "../shared/components/ErrorPanel";
import { Pill } from "../shared/components/Pill";
import { Skeleton } from "../shared/components/Skeleton";
import { useRattleStatus, useSources } from "../features/rattle/hooks";
import type { RattleStatus } from "../features/rattle/types";

export const Route = createFileRoute("/rattle")({
  component: RattlePage,
  errorComponent: RouteError,
});

function hoursSince(stamp: string): string {
  const m = stamp.match(/^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})(?:\.\d+)? ([+-])(\d{2})(\d{2})/);
  if (!m) return "";
  const t = Date.parse(`${m[1]}T${m[2]}${m[3]}${m[4]}:${m[5]}`);
  if (Number.isNaN(t)) return "";
  return `${((Date.now() - t) / 3_600_000).toFixed(1)} h ago`;
}

function StatusPanel({ s }: { readonly s: RattleStatus }) {
  const phase = s.check ? (s.check.exitCode === 0 ? "proved" : "refused") : s.compilerBuilt ? "compiler ready" : s.bootstrapExit !== null ? "bootstrap failed" : s.container === "running" ? "bootstrapping" : "not started";
  const tone = phase === "proved" || phase === "compiler ready" ? "ok" : phase === "refused" || phase === "bootstrap failed" ? "bad" : "wait";
  return (
    <section className="panel">
      <h2>Rattle compiler status <Pill tone={tone} text={phase} /></h2>
      <p className="fineprint">
        Rattle only runs on x86-64 Linux and has no prebuilt binary. It bootstraps from AnTT, then rebuilds itself 4 times (4 to 6 hours on native x86). Here it runs in the podman container <code>rattle-fun-rattle</code> under Rosetta, so it is slower.
      </p>
      <dl className="trusted">
        <div><dt>Container</dt><dd>{s.container}{s.startedAt ? `, started ${hoursSince(s.startedAt)}` : ""}</dd></div>
        <div><dt>Compiler built</dt><dd>{s.compilerBuilt ? "yes, build/rattle exists" : "not yet"}</dd></div>
        <div><dt>Bootstrap exit</dt><dd>{s.bootstrapExit === null ? "still running" : String(s.bootstrapExit)}</dd></div>
      </dl>
      {s.logTail ? <Code label="last bootstrap log lines" text={s.logTail} /> : null}
      {s.check ? <Code label={`bazel build //:elevator, exit ${s.check.exitCode}, ${s.check.checkedAt}`} text={s.check.output} /> : <p className="empty">No Rattle check has run yet. When the compiler is ready, run ./scripts/rattle-check.sh.</p>}
    </section>
  );
}

function RattlePage() {
  const status = useRattleStatus();
  const sources = useSources();
  return (
    <div className="stack">
      {status.error ? <ErrorPanel error={status.error} /> : status.isPending ? <Skeleton lines={4} label="Asking podman about the Rattle bootstrap" /> : <StatusPanel s={status.data} />}
      {sources.error ? <ErrorPanel error={sources.error} /> : sources.isPending ? <Skeleton lines={12} label="Loading the Rattle crate" /> : (
        <section className="panel">
          <h2>The same controller, as a Rattle crate</h2>
          <p className="fineprint">
            <code>decide</code> carries a contract: its result equals <code>specs.decide</code>, the AnTT function the guarantees are proved about. <code>travel</code> must reach the called floor, with a loop invariant and a measure that proves the loop ends. Rattle turns each <code>+</code>, <code>-</code> and loop into proof goals.
          </p>
          {Object.entries(sources.data.rattle).map(([name, text]) => <Code key={name} label={`rattle/elevator/${name}`} text={text} />)}
        </section>
      )}
    </div>
  );
}
