import type { Settings } from "../sim/simulation";
import type { Biome } from "../sim/vegetation";
import type { Terrain, WaterMode } from "../sim/landscape";
import type { PredatorKind } from "../sim/predators";
import type { FoodKind } from "../sim/species";
import type { Task, Weather } from "../sim/types";

export const DEFAULT_SETTINGS: Settings = {
  species: ["garden", "fire", "leafcutter", "harvester"],
  terrain: "hills",
  water: "pond",
  biome: "meadow",
  seed: 42,
};

export const SPEEDS: readonly { readonly label: string; readonly value: number }[] = [
  { label: "Pause", value: 0 },
  { label: "Slow", value: 0.25 },
  { label: "1x", value: 1 },
  { label: "2x", value: 2 },
  { label: "4x", value: 4 },
  { label: "8x", value: 8 },
];

export const TERRAIN_LABELS: Readonly<Record<Terrain, string>> = { flat: "Flat", hills: "Rolling hills", valley: "Valley" };
export const WATER_LABELS: Readonly<Record<WaterMode, string>> = { none: "Dry", pond: "Pond", stream: "Stream" };
export const BIOME_LABELS: Readonly<Record<Biome, string>> = { meadow: "Meadow", forest: "Forest", desert: "Desert", jungle: "Jungle" };
export const WEATHER_LABELS: Readonly<Record<Weather, string>> = { clear: "Sunny", rain: "Rain", snow: "Snow" };
export const FOOD_ICONS: Readonly<Record<FoodKind, string>> = { sugar: "🍬", apple: "🍎", seeds: "🌾", cricket: "🦗", leaf: "🍃", berries: "🫐" };
export const PREDATOR_ICONS: Readonly<Record<PredatorKind, string>> = { spider: "🕷️", beetle: "🪲", lizard: "🦎", antlion: "🌀" };
export const WEATHER_ICONS: Readonly<Record<Weather, string>> = { clear: "☀️", rain: "🌧️", snow: "❄️" };
export const FOOD_LABELS: Readonly<Record<FoodKind, string>> = { sugar: "Sugar", apple: "Apple", seeds: "Seeds", cricket: "Cricket", leaf: "Leaf", berries: "Berries" };
export const PREDATOR_LABELS: Readonly<Record<PredatorKind, string>> = { spider: "Spider", beetle: "Beetle", lizard: "Lizard", antlion: "Antlion" };
export const TASK_COLORS: Readonly<Record<Task, string>> = { forage: "#7fc46a", return: "#f2c14e", dig: "#c98149", haul: "#9b7653", nurse: "#8fb8e8" };
