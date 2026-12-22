import type { OntologyClass } from "../../api/types";
import { BOX, type Edge, layout } from "./hierarchy";

type Props = {
  readonly classes: readonly OntologyClass[];
  readonly selected: string;
  readonly onSelect: (id: string) => void;
};

export function ClassGraph({ classes, selected, onSelect }: Props) {
  const { nodes, edges, width, height } = layout(classes);
  return (
    <div className="graph-scroll">
      <svg viewBox={`-4 -4 ${width + 8} ${height + 8}`} style={{ minWidth: 900 }} aria-label="Class hierarchy">
        {edges.map((edge) => (
          <path
            key={`${edge.from.item.id} ${edge.to.item.id}`}
            className={edge.to.item.id === selected ? "edge active" : "edge"}
            d={curve(edge)}
          />
        ))}
        {nodes.map(({ item, x, y }) => (
          <g
            key={item.id}
            className={`node ${item.vocabulary}${item.id === selected ? " selected" : ""}`}
            transform={`translate(${x} ${y})`}
            role="button"
            tabIndex={0}
            aria-label={item.id}
            aria-pressed={item.id === selected}
            onClick={() => onSelect(item.id)}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                onSelect(item.id);
              }
            }}
          >
            <rect width={BOX.width} height={BOX.height} rx={6} strokeDasharray={item.inferred ? "5 3" : undefined} />
            <text x={10} y={19}>
              {item.id}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

function curve({ from, to }: Edge): string {
  const startX = from.x + BOX.width;
  const startY = from.y + BOX.height / 2;
  const endY = to.y + BOX.height / 2;
  const middle = (startX + to.x) / 2;
  return `M${startX} ${startY}C${middle} ${startY} ${middle} ${endY} ${to.x} ${endY}`;
}
