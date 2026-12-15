import { MAX_COLONIES, SPECIES, SPECIES_IDS, type SpeciesId } from "../sim/species";
import { Section } from "./Section";

type SpeciesPickerProps = { readonly picked: readonly SpeciesId[]; readonly onChange: (ids: readonly SpeciesId[]) => void };

export function SpeciesPicker({ picked, onChange }: SpeciesPickerProps) {
  const toggle = (id: SpeciesId) => onChange(picked.includes(id) ? picked.filter((p) => p !== id) : [...picked, id]);
  return (
    <Section title="Ant species" hint={`${picked.length}/${MAX_COLONIES} colonies`}>
      <div className="species-grid">
        {SPECIES_IDS.map((id) => {
          const sp = SPECIES[id];
          const on = picked.includes(id);
          const full = !on && picked.length >= MAX_COLONIES;
          return (
            <button type="button" key={id} className={on ? "species on" : "species"} disabled={full} onClick={() => toggle(id)} title={sp.blurb}>
              <span className="swatch" style={{ background: sp.color }} />
              <span className="species-text">
                <strong>{sp.name}</strong>
                <em>{sp.latin}</em>
                <small>{sp.blurb}</small>
              </span>
            </button>
          );
        })}
      </div>
    </Section>
  );
}
