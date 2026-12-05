import type { GaitName } from "../horse/gait";
import type { Landscape } from "../world/terrain";

export const TIMES = ["day", "night"] as const;
export type TimeOfDay = (typeof TIMES)[number];

export const WEATHERS = ["sunny", "rain", "snow"] as const;
export type Weather = (typeof WEATHERS)[number];

export type Settings = {
  readonly gait: GaitName;
  readonly jumping: boolean;
  readonly time: TimeOfDay;
  readonly weather: Weather;
  readonly landscape: Landscape;
  readonly xray: boolean;
};

export const INITIAL_SETTINGS: Settings = {
  gait: "run",
  jumping: false,
  time: "day",
  weather: "sunny",
  landscape: "colorado",
  xray: false,
};
