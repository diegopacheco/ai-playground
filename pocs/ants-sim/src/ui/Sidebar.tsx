import { TERRAINS, WATER_MODES, type Terrain, type WaterMode } from "../sim/landscape";
import { PREDATOR_KINDS, type PredatorKind } from "../sim/predators";
import type { Settings } from "../sim/simulation";
import { FOOD_KINDS, type FoodKind } from "../sim/species";
import { BIOMES, type Biome } from "../sim/vegetation";
import { NZ } from "../sim/grid";
import { BIOME_LABELS, FOOD_LABELS, PREDATOR_LABELS, TERRAIN_LABELS, WATER_LABELS } from "./options";
import { Chip, Section } from "./Section";
import { SpeciesPicker } from "./SpeciesPicker";

type SidebarProps = {
  readonly draft: Settings;
  readonly dirty: boolean;
  readonly biome: Biome;
  readonly autoFood: boolean;
  readonly cut: number;
  readonly trails: boolean;
  readonly onDraft: (s: Settings) => void;
  readonly onApply: () => void;
  readonly onBiome: (b: Biome) => void;
  readonly onFood: (k: FoodKind) => void;
  readonly onAutoFood: (on: boolean) => void;
  readonly onPredator: (k: PredatorKind) => void;
  readonly onClearPredators: () => void;
  readonly onCut: (cut: number) => void;
  readonly onTrails: (on: boolean) => void;
};

export function Sidebar(p: SidebarProps) {
  const { draft } = p;
  return (
    <aside className="sidebar panel">
      <SpeciesPicker picked={draft.species} onChange={(species) => p.onDraft({ ...draft, species })} />
      <Section title="Landscape">
        <div className="row">
          {TERRAINS.map((t: Terrain) => (
            <Chip key={t} label={TERRAIN_LABELS[t]} active={draft.terrain === t} onClick={() => p.onDraft({ ...draft, terrain: t })} />
          ))}
        </div>
        <div className="row">
          {WATER_MODES.map((w: WaterMode) => (
            <Chip key={w} label={WATER_LABELS[w]} active={draft.water === w} onClick={() => p.onDraft({ ...draft, water: w })} />
          ))}
        </div>
        <button type="button" className="primary" disabled={!p.dirty || draft.species.length === 0} onClick={p.onApply}>
          {draft.species.length === 0 ? "Pick at least 1 species" : p.dirty ? "Build new tank" : "Tank is up to date"}
        </button>
        <button type="button" className="ghost" onClick={() => p.onDraft({ ...draft, seed: draft.seed + 1 })}>
          New random layout (seed {draft.seed + 1})
        </button>
      </Section>
      <Section title="Vegetation" hint="changes live">
        <div className="row">
          {BIOMES.map((b) => (
            <Chip key={b} label={BIOME_LABELS[b]} active={p.biome === b} onClick={() => p.onBiome(b)} />
          ))}
        </div>
      </Section>
      <Section title="Drop food">
        <div className="row">
          {FOOD_KINDS.map((k) => (
            <Chip key={k} label={FOOD_LABELS[k]} onClick={() => p.onFood(k)} />
          ))}
        </div>
        <label className="toggle">
          <input type="checkbox" checked={p.autoFood} onChange={(e) => p.onAutoFood(e.target.checked)} />
          Random food falls from above
        </label>
      </Section>
      <Section title="Predators">
        <div className="row">
          {PREDATOR_KINDS.map((k) => (
            <Chip key={k} label={PREDATOR_LABELS[k]} onClick={() => p.onPredator(k)} />
          ))}
          <Chip label="Remove all" onClick={p.onClearPredators} />
        </div>
      </Section>
      <Section title="See inside" hint={p.cut === 0 ? "glass view" : `cut ${p.cut} rows`}>
        <input type="range" min={0} max={NZ - 4} value={p.cut} onChange={(e) => p.onCut(Number(e.target.value))} />
        <label className="toggle">
          <input type="checkbox" checked={p.trails} onChange={(e) => p.onTrails(e.target.checked)} />
          Show pheromone trails
        </label>
      </Section>
    </aside>
  );
}
