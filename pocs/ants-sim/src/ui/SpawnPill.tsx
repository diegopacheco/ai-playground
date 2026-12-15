import { PREDATOR_KINDS, type PredatorKind } from "../sim/predators";
import { FOOD_KINDS, type FoodKind } from "../sim/species";
import { FOOD_ICONS, FOOD_LABELS, PREDATOR_ICONS, PREDATOR_LABELS } from "./options";

type SpawnPillProps = {
  readonly onFood: (k: FoodKind) => void;
  readonly onPredator: (k: PredatorKind) => void;
  readonly onClearPredators: () => void;
};

function Tool({ icon, label, onClick }: { readonly icon: string; readonly label: string; readonly onClick: () => void }) {
  return (
    <button type="button" className="tool" data-label={label} aria-label={label} onClick={onClick}>
      {icon}
    </button>
  );
}

export function SpawnPill(p: SpawnPillProps) {
  return (
    <nav className="pill panel">
      {FOOD_KINDS.map((k) => (
        <Tool key={k} icon={FOOD_ICONS[k]} label={`Drop ${FOOD_LABELS[k]}`} onClick={() => p.onFood(k)} />
      ))}
      <hr />
      {PREDATOR_KINDS.map((k) => (
        <Tool key={k} icon={PREDATOR_ICONS[k]} label={`Add ${PREDATOR_LABELS[k]}`} onClick={() => p.onPredator(k)} />
      ))}
      <Tool icon="🧹" label="Remove all predators" onClick={p.onClearPredators} />
    </nav>
  );
}
