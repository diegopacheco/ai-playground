import { bool, list, num, object, optionalText, text } from "../../../shared/parse";

type Step = { readonly step: string; readonly request: string; readonly expected: number; readonly status: number; readonly ok: boolean; readonly response: string | null };
type Evidence = { readonly runId: string; readonly entryPoint: string; readonly passed: number; readonly failed: number; readonly steps: readonly Step[] };

function parseEvidence(raw: string): Evidence {
  const o = object(JSON.parse(raw));
  return {
    runId: text(o, "runId"),
    entryPoint: text(o, "entryPoint"),
    passed: num(o, "passed"),
    failed: num(o, "failed"),
    steps: list(o["steps"], (s) => {
      const step = object(s);
      return {
        step: text(step, "step"),
        request: text(step, "request"),
        expected: num(step, "expected"),
        status: num(step, "status"),
        ok: bool(step, "ok"),
        response: optionalText(step, "response"),
      };
    }),
  };
}

export function EvidenceTab({ raw }: { readonly raw: string | undefined }) {
  if (!raw) return <p className="empty">No verification run yet. Run ./scripts/verify.sh and reload.</p>;
  const evidence = parseEvidence(raw);
  return (
    <div className="stack">
      <p className="intro">
        Run <code>{evidence.runId}</code> through {evidence.entryPoint}: {evidence.passed} of {evidence.passed + evidence.failed} steps passed.
      </p>
      <table className="table" aria-label="Verification steps">
        <thead>
          <tr>
            <th>Step</th>
            <th>Request</th>
            <th>Expected</th>
            <th>Got</th>
            <th>Response</th>
          </tr>
        </thead>
        <tbody>
          {evidence.steps.map((s) => (
            <tr key={s.step}>
              <td>{s.step}</td>
              <td className="mono">{s.request}</td>
              <td>{s.expected}</td>
              <td>
                <span className={`badge ${s.ok ? "pass" : "fail"}`}>{s.status}</span>
              </td>
              <td className="mono small-text">{s.response}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
