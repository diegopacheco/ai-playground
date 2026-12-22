import { type ColumnDef, type RowData, tableFeatures, useTable } from "@tanstack/react-table";

export const plainFeatures = tableFeatures({});

type Props<T extends RowData> = {
  readonly caption: string;
  readonly columns: ColumnDef<typeof plainFeatures, T>[];
  readonly data: readonly T[];
  readonly empty: string;
};

export function DataTable<T extends RowData>({ caption, columns, data, empty }: Props<T>) {
  const table = useTable({ features: plainFeatures, columns, data });
  if (data.length === 0) return <p className="empty">{empty}</p>;
  return (
    <div className="table-scroll">
      <table>
        <caption>{caption}</caption>
        <thead>
          {table.getHeaderGroups().map((group) => (
            <tr key={group.id}>
              {group.headers.map((header) => (
                <th key={header.id} scope="col">
                  <table.FlexRender header={header} />
                </th>
              ))}
            </tr>
          ))}
        </thead>
        <tbody>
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
    </div>
  );
}
