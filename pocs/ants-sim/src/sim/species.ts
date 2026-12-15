export const FOOD_KINDS = ["sugar", "apple", "seeds", "cricket", "leaf", "berries"] as const;
export type FoodKind = (typeof FOOD_KINDS)[number];

export const SPECIES_IDS = ["garden", "fire", "leafcutter", "carpenter", "army", "harvester", "honeypot", "bullet"] as const;
export type SpeciesId = (typeof SPECIES_IDS)[number];

export type Species = {
  readonly id: SpeciesId;
  readonly name: string;
  readonly latin: string;
  readonly blurb: string;
  readonly color: string;
  readonly size: number;
  readonly speed: number;
  readonly dig: number;
  readonly nestPerAnt: number;
  readonly aggression: number;
  readonly attack: number;
  readonly hp: number;
  readonly load: number;
  readonly lifespan: number;
  readonly layInterval: number;
  readonly devTime: number;
  readonly cap: number;
  readonly prefs: Readonly<Record<FoodKind, number>>;
};

export const MAX_COLONIES = 6;

export const SPECIES: Readonly<Record<SpeciesId, Species>> = {
  garden: {
    id: "garden", name: "Black Garden Ant", latin: "Lasius niger", blurb: "Sugar lovers, steady diggers, big trails",
    color: "#2b2b30", size: 0.9, speed: 4, dig: 0.7, nestPerAnt: 2.5, aggression: 0.3, attack: 1, hp: 4, load: 1.2,
    lifespan: 420, layInterval: 2.2, devTime: 22, cap: 400,
    prefs: { sugar: 1, apple: 0.8, seeds: 0.4, cricket: 0.6, leaf: 0.05, berries: 0.9 },
  },
  fire: {
    id: "fire", name: "Red Fire Ant", latin: "Solenopsis invicta", blurb: "Aggressive swarmers that kill predators",
    color: "#c2401f", size: 0.8, speed: 4.6, dig: 0.75, nestPerAnt: 2.2, aggression: 0.95, attack: 2.5, hp: 4, load: 1,
    lifespan: 360, layInterval: 1.8, devTime: 20, cap: 400,
    prefs: { sugar: 0.8, apple: 0.5, seeds: 0.7, cricket: 1, leaf: 0.05, berries: 0.6 },
  },
  leafcutter: {
    id: "leafcutter", name: "Leafcutter Ant", latin: "Atta cephalotes", blurb: "Harvests leaves from plants to farm fungus",
    color: "#a4562c", size: 1.15, speed: 3.6, dig: 0.95, nestPerAnt: 3.5, aggression: 0.5, attack: 2, hp: 6, load: 1.5,
    lifespan: 480, layInterval: 2, devTime: 24, cap: 400,
    prefs: { sugar: 0.15, apple: 0.3, seeds: 0.1, cricket: 0.05, leaf: 1, berries: 0.3 },
  },
  carpenter: {
    id: "carpenter", name: "Carpenter Ant", latin: "Camponotus pennsylvanicus", blurb: "Large and strong, slow to dig soil",
    color: "#3a2418", size: 1.45, speed: 3.8, dig: 0.35, nestPerAnt: 2, aggression: 0.45, attack: 3, hp: 8, load: 2,
    lifespan: 600, layInterval: 3.5, devTime: 30, cap: 220,
    prefs: { sugar: 1, apple: 0.7, seeds: 0.2, cricket: 0.9, leaf: 0.05, berries: 0.8 },
  },
  army: {
    id: "army", name: "Army Ant", latin: "Eciton burchellii", blurb: "Nomadic raiders, barely dig, hunt in waves",
    color: "#7a4422", size: 1.05, speed: 6, dig: 0.12, nestPerAnt: 0.4, aggression: 1, attack: 3.5, hp: 5, load: 1.5,
    lifespan: 300, layInterval: 1.2, devTime: 18, cap: 400,
    prefs: { sugar: 0.3, apple: 0.25, seeds: 0.15, cricket: 1, leaf: 0, berries: 0.3 },
  },
  harvester: {
    id: "harvester", name: "Red Harvester Ant", latin: "Pogonomyrmex barbatus", blurb: "Seed collectors that build deep granaries",
    color: "#8e1f1f", size: 1.05, speed: 3.9, dig: 0.85, nestPerAnt: 3, aggression: 0.6, attack: 2.5, hp: 6, load: 1.5,
    lifespan: 500, layInterval: 2.4, devTime: 24, cap: 350,
    prefs: { sugar: 0.3, apple: 0.3, seeds: 1, cricket: 0.4, leaf: 0.1, berries: 0.4 },
  },
  honeypot: {
    id: "honeypot", name: "Honeypot Ant", latin: "Myrmecocystus mexicanus", blurb: "Stores nectar in living larder workers",
    color: "#d39b3c", size: 1, speed: 4, dig: 0.7, nestPerAnt: 2.5, aggression: 0.3, attack: 1.2, hp: 4, load: 2,
    lifespan: 450, layInterval: 2.4, devTime: 24, cap: 350,
    prefs: { sugar: 1, apple: 0.8, seeds: 0.2, cricket: 0.4, leaf: 0.05, berries: 1 },
  },
  bullet: {
    id: "bullet", name: "Bullet Ant", latin: "Paraponera clavata", blurb: "Huge solitary foragers with a brutal sting",
    color: "#1e140e", size: 1.9, speed: 3.2, dig: 0.5, nestPerAnt: 3, aggression: 0.85, attack: 7, hp: 14, load: 2.5,
    lifespan: 700, layInterval: 5, devTime: 34, cap: 90,
    prefs: { sugar: 0.9, apple: 0.6, seeds: 0.2, cricket: 1, leaf: 0.05, berries: 0.7 },
  },
};

export function pickSpecies(ids: readonly SpeciesId[]): readonly Species[] {
  if (ids.length === 0) throw new Error("pick at least one species");
  if (ids.length > MAX_COLONIES) throw new Error(`pick at most ${MAX_COLONIES} species`);
  if (new Set(ids).size !== ids.length) throw new Error("each species can be picked once");
  return ids.map((id) => SPECIES[id]);
}
