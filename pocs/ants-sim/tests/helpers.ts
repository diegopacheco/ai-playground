import { Simulation, type Settings } from "../src/sim/simulation";

export function makeSim(over: Partial<Settings> = {}): Simulation {
  return new Simulation({ species: ["garden"], terrain: "flat", water: "none", biome: "desert", seed: 7, ...over });
}

export function run(sim: Simulation, ticks: number): void {
  for (let i = 0; i < ticks; i++) sim.step();
}
