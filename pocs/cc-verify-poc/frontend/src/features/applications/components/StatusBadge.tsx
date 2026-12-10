import { type Status, statusLabel } from "../types";

export function StatusBadge({ status }: { readonly status: Status }) {
  return <span className={`badge ${status.toLowerCase()}`}>{statusLabel(status)}</span>;
}
