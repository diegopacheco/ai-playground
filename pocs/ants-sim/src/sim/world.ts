import type { Rng } from "./rng";
import type { Soil } from "./soil";
import type { Colony, FoodItem, Weather } from "./types";

export type World = {
  readonly soil: Soil;
  readonly rng: Rng;
  readonly colonies: readonly Colony[];
  foods: FoodItem[];
  readonly exit: Uint16Array;
  weather: Weather;
  time: number;
};
