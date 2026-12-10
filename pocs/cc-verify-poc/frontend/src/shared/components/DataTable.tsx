import { type ColumnDef, createColumnHelper, type RowData, tableFeatures, useTable } from "@tanstack/react-table";
import { useMemo } from "react";

export const tableKit = tableFeatures({});
export type TableKit = typeof tableKit;

export function columnHelper<T extends RowData>() {
  return createColumnHelper<TableKit, T>();
}

type DataTableProps<T extends RowData> = {
  readonly label: string;
  readonly rows: readonly T[] | undefined;
  readonly columns: ColumnDef<TableKit, T, unknown>[];
  readonly loading: boolean;
  readonly empty: string;
};

export function DataTable<T extends RowData>({ label, rows, columns, loading, empty }: DataTableProps<T>) {
  const data = useMemo(() => [...(rows ?? [])], [rows]);
  const table = useTable({ features: tableKit, columns, data });
  return (
    <table className="table" aria-label={label}>
      <thead>
        {table.getHeaderGroups().map((group) => (
          <tr key={group.id}>
            {group.headers.map((header) => (
              <th key={header.id}>{header.isPlaceholder ? null : <table.FlexRender header={header} />}</th>
            ))}
          </tr>
        ))}
      </thead>
      <tbody>
        {loading &&
          [0, 1, 2].map((i) => (
            <tr key={`skeleton-${i}`}>
              {columns.map((_, c) => (
                <td key={c}>
                  <span className="skeleton" />
                </td>
              ))}
            </tr>
          ))}
        {!loading && data.length === 0 && (
          <tr>
            <td colSpan={columns.length} className="empty">
              {empty}
            </td>
          </tr>
        )}
        {table.getRowModel().rows.map((row) => (
          <tr key={row.id}>
            {row.getAllCells().map((cell) => (
              <td key={cell.id}>
                <table.FlexRender cell={cell} />
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
