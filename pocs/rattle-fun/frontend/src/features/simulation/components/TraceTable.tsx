import { createColumnHelper } from "@tanstack/react-table";
import { DataTable, type Columns, type Features } from "../../../shared/components/DataTable";
import { describe, eventText } from "../monitor";
import type { CarState } from "../types";

type Row = { readonly step: number; readonly state: CarState; readonly what: string };

const helper = createColumnHelper<Features, Row>();

const columns: Columns<Row> = helper.columns([
  helper.accessor("step", { header: "Step" }),
  helper.accessor((r) => r.state.floor, { id: "floor", header: "Floor" }),
  helper.accessor((r) => (r.state.doorsOpen ? "open" : "closed"), { id: "doors", header: "Doors" }),
  helper.accessor((r) => (r.state.queue.length === 0 ? "none" : r.state.queue.join(", ")), { id: "queue", header: "Calls left" }),
  helper.accessor("what", { header: "What the proved step did" }),
]);

type TraceTableProps = { readonly trace: readonly CarState[]; readonly active: number };

export function TraceTable({ trace, active }: TraceTableProps) {
  const rows: Row[] = trace.map((state, step) => ({ step, state, what: eventText(describe(trace[step - 1], state), state) }));
  return <DataTable data={rows} columns={columns} empty="No run yet. Pick calls and press Run." activeRow={active} />;
}
