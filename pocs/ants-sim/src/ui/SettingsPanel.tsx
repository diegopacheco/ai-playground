import { TERRAINS, WATER_MODES, type Terrain, type WaterMode } from "../sim/landscape";
import type { CameraPreset } from "../render/stage";
import type { Settings } from "../sim/simulation";
import { BIOMES, type Biome } from "../sim/vegetation";
import { NZ } from "../sim/grid";
import { BIOME_LABELS, TERRAIN_LABELS, WATER_LABELS } from "./options";
import { Chip, Section } from "./Section";
import { SpeciesPicker } from "./SpeciesPicker";

const CAMERAS: readonly { readonly id: CameraPreset; readonly label: string }[] = [
  { id: "glass", label: "Glass" },
  { id: "surface", label: "Surface" },
  { id: "orbit", label: "Orbit" },
];

type SettingsProps = {
  readonly draft: Settings;
  readonly dirty: boolean;
  readonly biome: Biome;
  readonly autoFood: boolean;
  readonly cut: number;
  readonly trails: boolean;
  readonly onDraft: (s: Settings) => void;
  readonly onApply: () => void;
  readonly onBiome: (b: Biome) => void;
  readonly onAutoFood: (on: boolean) => void;
  readonly onCamera: (p: CameraPreset) => void;
  readonly onCut: (cut: number) => void;
  readonly onTrails: (on: boolean) => void;
};

export function SettingsPanel(p: SettingsProps) {
  const { draft } = p;
  return (
    <aside className="settings panel">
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
      <Section title="Food">
        <label className="toggle">
          <input type="checkbox" checked={p.autoFood} onChange={(e) => p.onAutoFood(e.target.checked)} />
          Random food falls from above
        </label>
      </Section>
      <Section title="Camera">
        <div className="row">
          {CAMERAS.map((c) => (
            <Chip key={c.id} label={c.label} onClick={() => p.onCamera(c.id)} />
          ))}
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
