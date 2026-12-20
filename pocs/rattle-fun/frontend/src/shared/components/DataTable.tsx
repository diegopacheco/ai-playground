import { flexRender, tableFeatures, useTable, type RowData, type TableOptions } from "@tanstack/react-table";

export const features = tableFeatures({});

export type Features = typeof features;
export type Columns<T extends RowData> = TableOptions<Features, T>["columns"];

type DataTableProps<T extends RowData> = { readonly data: readonly T[]; readonly columns: Columns<T>; readonly empty: string; readonly activeRow?: number };

export function DataTable<T extends RowData>({ data, columns, empty, activeRow }: DataTableProps<T>) {
  const table = useTable({ features, columns, data });
  if (data.length === 0) return <p className="empty">{empty}</p>;
  return (
    <table className="data">
      <thead>
        {table.getHeaderGroups().map((group) => (
          <tr key={group.id}>
            {group.headers.map((h) => (
              <th key={h.id}>{h.isPlaceholder ? null : flexRender(h.column.columnDef.header, h.getContext())}</th>
            ))}
          </tr>
        ))}
      </thead>
      <tbody>
        {table.getRowModel().rows.map((row) => (
          <tr key={row.id} className={row.index === activeRow ? "active" : undefined}>
            {row.getAllCells().map((cell) => (
              <td key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
