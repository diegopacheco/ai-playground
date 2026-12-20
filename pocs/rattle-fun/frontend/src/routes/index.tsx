import { useEffect, useState } from "react";
import { createFileRoute } from "@tanstack/react-router";
import { useForm } from "@tanstack/react-form";
import { ErrorPanel, RouteError } from "../shared/components/ErrorPanel";
import { Pill } from "../shared/components/Pill";
import { Shaft } from "../features/simulation/components/Shaft";
import { Monitors } from "../features/simulation/components/Monitors";
import { TraceTable } from "../features/simulation/components/TraceTable";
import { useSimulate } from "../features/simulation/hooks";
import { describe, eventText } from "../features/simulation/monitor";
import { FLOORS, MAX_CALLS, type SimInput } from "../features/simulation/types";

export const Route = createFileRoute("/")({
  component: ElevatorPage,
  errorComponent: RouteError,
});

const PRESETS: readonly { readonly name: string; readonly input: SimInput }[] = [
  { name: "Morning rush", input: { floor: 0, doorsOpen: true, calls: [4, 0, 3, 0] } },
  { name: "Zig zag", input: { floor: 2, doorsOpen: false, calls: [4, 0, 3, 1] } },
  { name: "Same floor twice", input: { floor: 1, doorsOpen: false, calls: [1, 1, 2] } },
];

const STEP_MS = 650;

function ElevatorPage() {
  const sim = useSimulate();
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const form = useForm({
    defaultValues: { floor: 0, doorsOpen: false, calls: [3, 1] as number[] },
    onSubmit: ({ value }) => {
      setStep(0);
      sim.mutate(value, { onSuccess: () => setPlaying(true) });
    },
  });

  const trace = sim.data?.trace ?? [];
  const last = Math.max(trace.length - 1, 0);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setStep((s) => (s >= last ? s : s + 1)), STEP_MS);
    return () => clearInterval(id);
  }, [playing, last]);

  useEffect(() => {
    if (playing && step >= last) setPlaying(false);
  }, [playing, step, last]);

  return (
    <div className="ride">
      <form.Subscribe selector={(s) => s.values}>
        {(values) => {
          const shown = trace[step] ?? { floor: values.floor, doorsOpen: values.doorsOpen, queue: values.calls };
          const addCall = (f: number) => {
            if (values.calls.length >= MAX_CALLS) return;
            form.setFieldValue("calls", [...values.calls, f]);
            sim.reset();
            setStep(0);
          };
          return (
            <>
              <section className="panel shaft-panel">
                <Shaft car={shown} onCall={sim.data || sim.isPending ? undefined : addCall} />
                <p className="now" aria-live="polite">
                  {sim.data ? <>Step {step} of {last}: {eventText(describe(trace[step - 1], shown), shown)}</> : "Press a floor's call button to queue calls."}
                </p>
              </section>
              <section className="panel controls">
                <h2>Plan a ride</h2>
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    void form.handleSubmit();
                  }}
                >
                  <form.Field name="floor">
                    {(field) => (
                      <label>
                        Car starts at
                        <select value={field.state.value} onChange={(e) => { field.handleChange(Number(e.target.value)); sim.reset(); }}>
                          {FLOORS.map((f) => (
                            <option key={f} value={f}>Floor {f}</option>
                          ))}
                        </select>
                      </label>
                    )}
                  </form.Field>
                  <form.Field name="doorsOpen">
                    {(field) => (
                      <label className="check">
                        <input type="checkbox" checked={field.state.value} onChange={(e) => { field.handleChange(e.target.checked); sim.reset(); }} />
                        Doors start open
                      </label>
                    )}
                  </form.Field>
                  <div className="queue">
                    <span>Calls, in order:</span>
                    {values.calls.length === 0 ? <em>none yet</em> : values.calls.map((c, i) => <span key={i} className="chip">{c}</span>)}
                    <button type="button" className="link" onClick={() => { form.setFieldValue("calls", []); sim.reset(); }}>clear</button>
                  </div>
                  <div className="presets">
                    {PRESETS.map((p) => (
                      <button key={p.name} type="button" className="ghost" onClick={() => { form.setFieldValue("floor", p.input.floor); form.setFieldValue("doorsOpen", p.input.doorsOpen); form.setFieldValue("calls", [...p.input.calls]); sim.reset(); setStep(0); }}>
                        {p.name}
                      </button>
                    ))}
                  </div>
                  <div className="actions">
                    <button type="submit" className="primary" disabled={sim.isPending || values.calls.length === 0}>
                      {sim.isPending ? "AnTT is computing the run" : "Run the proved step function"}
                    </button>
                    {sim.data ? (
                      <>
                        <button type="button" className="ghost" onClick={() => { setStep(0); setPlaying(true); }}>Replay</button>
                        <input aria-label="Step" type="range" min={0} max={last} value={step} onChange={(e) => { setPlaying(false); setStep(Number(e.target.value)); }} />
                      </>
                    ) : null}
                  </div>
                  {sim.isPending ? <div className="progress"><div /></div> : null}
                </form>
                {sim.error ? <ErrorPanel error={sim.error} /> : null}
                {sim.data ? (
                  <p className="fineprint">
                    <Pill tone="info" text={`${sim.data.steps} steps in ${sim.data.ms} ms`} /> Each state below was computed by <code>antt nf</code> running <code>step</code> from <code>antt/src/Elevator.antt</code>, the same definition the proofs talk about.
                  </p>
                ) : null}
                <h3>Guarantees, watched live on this run</h3>
                <Monitors trace={trace} upTo={step} />
              </section>
              <section className="panel wide">
                <h2>Trace</h2>
                <TraceTable trace={trace} active={step} />
              </section>
            </>
          );
        }}
      </form.Subscribe>
    </div>
  );
}
