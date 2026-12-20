import { createFileRoute } from "@tanstack/react-router";
import { RouteError } from "../shared/components/ErrorPanel";

export const Route = createFileRoute("/guarantees")({
  component: GuaranteesPage,
  errorComponent: RouteError,
});

const PROVED = [
  "The car never changes floor while its doors are open.",
  "The doors only open on the floor where the car already is.",
  "The car moves at most one floor per step, up or down.",
  "If the car and all calls are on floors 0 to 4, the car stays on floors 0 to 4, forever (by induction over steps).",
  "No call is ever lost. A call leaves the queue only when the car is at that floor with the doors open.",
  "The next call is served in exactly distance + 1 steps from a closed car, or distance + 2 from an open one.",
];

const TRUSTED = [
  ["AnTT's kernel", "The small core that re-checks every proof term. AnTT has a fast kernel (used here) and a slow kernel verified with Aeneas."],
  ["The native nat extension", "Arithmetic on numbers is computed natively by Rust's num-bigint. antt report lists it under trust."],
  ["The model matches the real lift", "The proofs are about Elevator.antt. Nothing proves that a real motor and door sensor behave like st, step and decide."],
  ["arm64 build of AnTT", "Anthropic only tested AnTT on x86-64 Linux. This POC runs it on arm64 macOS. All checks pass, but that platform is untested upstream."],
];

const NOT_PROVED = [
  "Fairness between calls: calls are served first come, first served. The proof says each is served, not that the order is smart.",
  "Timing in seconds: a step is one decision. Door timers and motor speed are outside the model.",
  "Hardware faults: a stuck door or a power cut is not modeled.",
  "The Rattle program on the Rattle tab: its contracts are proved only after the Rattle compiler finishes bootstrapping. Until then it is unchecked text.",
];

function GuaranteesPage() {
  return (
    <div className="stack">
      <section className="panel">
        <h2>Proved, for every possible state</h2>
        <p className="fineprint">A test checks the cases you thought of. A proof covers every floor, every door state and every queue, including ones nobody tried.</p>
        <ol className="plain-list">
          {PROVED.map((p) => <li key={p}>{p}</li>)}
        </ol>
      </section>
      <section className="panel">
        <h2>What these proofs rest on</h2>
        <dl className="trusted">
          {TRUSTED.map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
      </section>
      <section className="panel warn">
        <h2>Not guaranteed</h2>
        <ul className="plain-list">
          {NOT_PROVED.map((p) => <li key={p}>{p}</li>)}
        </ul>
      </section>
    </div>
  );
}
