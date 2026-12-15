import { assignTask, decide } from "./behavior";
import { createColony, lifecycle, newAnt } from "./colony";
import { CELLS, LAYER, NX, idx, xOf, yOf, zOf } from "./grid";
import { MAX_DROPS, makeFood, randomSurfaceCell } from "./foods";
import { generate, type Terrain, type WaterMode } from "./landscape";
import { bfs, computeWalk, surfaceSources } from "./nav";
import { PREDATORS, createPredator, onSurface, stepPredator, type Predator, type PredatorKind } from "./predators";
import { createRng, pick, type Rng } from "./rng";
import { Soil } from "./soil";
import { FOOD_KINDS, pickSpecies, type FoodKind, type SpeciesId } from "./species";
import type { Ant, Colony, ColonyStats, DeathCause, Task, Weather } from "./types";
import { growPlants, type Biome, type Plant } from "./vegetation";
import { addRain, evaporate, flowWater } from "./water";
import type { World } from "./world";

export type Settings = {
  readonly species: readonly SpeciesId[];
  readonly terrain: Terrain;
  readonly water: WaterMode;
  readonly biome: Biome;
  readonly seed: number;
};

export type SimEvent = { readonly id: number; readonly t: number; readonly text: string };

export type ColonySnapshot = {
  readonly id: number;
  readonly speciesId: SpeciesId;
  readonly name: string;
  readonly color: string;
  readonly workers: number;
  readonly brood: number;
  readonly food: number;
  readonly excavated: number;
  readonly queenAlive: boolean;
  readonly history: readonly number[];
  readonly stats: Readonly<ColonyStats>;
  readonly tasks: Readonly<Record<Task, number>>;
};

export type Snapshot = {
  readonly time: number;
  readonly weather: Weather;
  readonly colonies: readonly ColonySnapshot[];
  readonly predators: number;
  readonly foods: number;
  readonly water: number;
  readonly events: readonly SimEvent[];
};

export const TICK = 0.05;
export const MAX_ANTS = 2400;
const FOOD_INTERVAL = 9;
const MAX_CORPSES = 50;

export class Simulation {
  readonly soil = new Soil();
  readonly rng: Rng;
  readonly world: World;
  readonly colonies: Colony[] = [];
  ants: Ant[] = [];
  predators: Predator[] = [];
  plants: Plant[] = [];
  events: SimEvent[] = [];
  autoFood = true;
  snow = 0;
  tick = 0;
  private readonly walk = new Uint8Array(CELLS);
  private readonly queue = new Int32Array(CELLS);
  private readonly stamp = new Uint32Array(CELLS);
  private readonly baselineWater: number;
  private readonly cap: number;
  private ids = 1;
  private navTimer = 0;
  private foodTimer = FOOD_INTERVAL;
  private floodNotice = 0;

  constructor(readonly settings: Settings) {
    const species = pickSpecies(settings.species);
    this.rng = createRng(settings.seed);
    generate(this.soil, settings.terrain, settings.water, this.rng);
    this.baselineWater = this.soil.waterCount;
    this.world = { soil: this.soil, rng: this.rng, colonies: this.colonies, foods: [], exit: new Uint16Array(CELLS), weather: "clear", time: 0 };
    this.cap = Math.floor(MAX_ANTS / species.length);
    species.forEach((sp, i) => {
      const x = Math.round(((i + 0.5) * NX) / species.length);
      const { colony, workers } = createColony(i, sp, this.soil, x, this.rng, () => this.nextId());
      this.colonies.push(colony);
      this.ants.push(...workers);
    });
    this.setBiome(settings.biome);
    this.refreshNav();
    for (let k = 0; k < 4; k++) this.dropFood(pick(this.rng, FOOD_KINDS));
    for (const a of this.ants) {
      const col = this.colonies[a.colony];
      if (col) assignTask(a, col, this.world);
    }
    this.log(`${species.length} colonies founded`);
  }

  get entrances(): number[] {
    return this.colonies.map((c) => c.entranceX);
  }

  private nextId(): number {
    return this.ids++;
  }

  private log(text: string): void {
    this.events = [{ id: this.nextId(), t: this.world.time, text }, ...this.events].slice(0, 14);
  }

  setWeather(weather: Weather): void {
    if (weather === this.world.weather) return;
    this.world.weather = weather;
    this.log(weather === "clear" ? "The sky clears" : weather === "rain" ? "Rain starts to fall" : "Snow starts to fall");
  }

  setBiome(biome: Biome): void {
    const { plants, foods } = growPlants(this.soil, biome, this.rng, this.entrances, () => this.nextId());
    this.plants = plants;
    this.world.foods = [...this.world.foods.filter((f) => f.source !== "plant"), ...foods];
  }

  dropFood(kind: FoodKind): boolean {
    if (this.world.foods.filter((f) => f.source === "drop").length >= MAX_DROPS) return false;
    const cell = randomSurfaceCell(this.soil, this.rng, this.entrances, 3);
    if (cell < 0) return false;
    this.world.foods.push(makeFood(this.nextId(), kind, cell, "drop"));
    return true;
  }

  spawnPredator(kind: PredatorKind): void {
    const cell = randomSurfaceCell(this.soil, this.rng, this.entrances, kind === "antlion" ? 3 : 0);
    if (cell < 0) return;
    this.predators.push(createPredator(this.nextId(), kind, xOf(cell) + 0.5, zOf(cell) + 0.5));
    this.log(`A ${PREDATORS[kind].name} arrives`);
  }

  clearPredators(): void {
    this.predators = [];
  }

  private refreshNav(): void {
    computeWalk(this.soil, this.walk);
    bfs(this.walk, surfaceSources(this.soil, this.walk), this.world.exit, this.queue);
    for (const c of this.colonies) bfs(this.walk, c.chamber, c.home, this.queue);
  }

  private kill(a: Ant, cause: DeathCause): void {
    if (!a.alive) return;
    a.alive = false;
    const col = this.colonies[a.colony];
    if (!col) return;
    col.stats[cause]++;
    if (a.queen) this.log(`The ${col.species.name} queen died (${cause})`);
    if (cause === "killed" && !this.soil.covered(a.cell)) {
      const corpses = this.world.foods.filter((f) => f.source === "corpse");
      if (corpses.length >= MAX_CORPSES) this.world.foods = this.world.foods.filter((f) => f !== corpses[0]);
      this.world.foods.push(makeFood(this.nextId(), "cricket", a.cell, "corpse", 1.5));
    }
  }

  private unbury(a: Ant): void {
    let c = a.cell;
    while (c >= 0 && c < CELLS && this.soil.isSolid(c)) c += LAYER;
    if (c >= CELLS) {
      this.kill(a, "aged");
      return;
    }
    a.cell = c;
    a.next = c;
    a.prev = c;
    a.y = yOf(c);
  }

  private moveAnt(a: Ant, col: Colony, dt: number): void {
    const w = this.world;
    if (a.next === a.cell) {
      decide(a, col, w);
      if (a.next === a.cell) return;
    }
    if (this.soil.isSolid(a.next)) {
      a.next = a.cell;
      return;
    }
    const sp = col.species;
    const weather = w.weather === "snow" ? 0.45 : w.weather === "rain" ? 0.85 : 1;
    const load = a.carry.kind === "soil" ? 0.8 : 1;
    const water = this.soil.isWater(a.cell) ? 0.5 : 1;
    let budget = sp.speed * weather * load * water * dt;
    while (budget > 0) {
      const tx = xOf(a.next) + 0.5;
      const ty = yOf(a.next);
      const tz = zOf(a.next) + 0.5;
      const dx = tx - a.x;
      const dy = ty - a.y;
      const dz = tz - a.z;
      const d = Math.hypot(dx, dy, dz);
      if (d > budget) {
        a.x += (dx / d) * budget;
        a.y += (dy / d) * budget;
        a.z += (dz / d) * budget;
        return;
      }
      a.x = tx;
      a.y = ty;
      a.z = tz;
      budget -= d;
      a.cell = a.next;
      decide(a, col, w);
      if (a.next === a.cell || this.soil.isSolid(a.next)) {
        a.next = a.cell;
        return;
      }
    }
  }

  private updateAnts(dt: number): void {
    for (const a of this.ants) {
      if (!a.alive) continue;
      const col = this.colonies[a.colony];
      if (!col) continue;
      a.age += dt;
      if (a.age > a.lifespan) {
        this.kill(a, "aged");
        continue;
      }
      if (this.soil.isSolid(a.cell)) this.unbury(a);
      if (this.soil.isWater(a.cell)) {
        a.hp -= 1.6 * dt;
        if (a.hp <= 0) {
          this.kill(a, "drowned");
          continue;
        }
      }
      a.timer += dt;
      if (a.fight > 0) {
        a.fight -= dt;
        continue;
      }
      this.moveAnt(a, col, dt);
    }
  }

  private combat(dt: number): void {
    const cells = new Map<number, Ant[]>();
    const add = (a: Ant) => {
      const list = cells.get(a.cell);
      if (list) list.push(a);
      else cells.set(a.cell, [a]);
    };
    for (const a of this.ants) if (a.alive) add(a);
    for (const c of this.colonies) if (c.queen.alive) add(c.queen);
    for (const list of cells.values()) {
      if (list.length < 2) continue;
      for (const a of list) {
        const enemy = list.find((b) => b.colony !== a.colony && b.alive);
        if (!enemy || !a.alive || a.queen) continue;
        const sp = this.colonies[a.colony]?.species;
        if (!sp || this.rng() > sp.aggression * dt * 6) continue;
        enemy.hp -= sp.attack * 0.5;
        a.fight = 0.4;
        enemy.fight = 0.4;
        if (enemy.hp <= 0) this.kill(enemy, "killed");
      }
    }
  }

  private updatePredators(dt: number): void {
    const w = this.world;
    for (const p of this.predators) {
      stepPredator(p, w, this.ants, dt, (a) => {
        this.kill(a, "eaten");
      });
      const reach = PREDATORS[p.kind].reach + 0.6;
      for (const a of this.ants) {
        if (!onSurface(w, a)) continue;
        const sp = this.colonies[a.colony]?.species;
        if (!sp || sp.aggression < 0.45) continue;
        if (Math.abs(a.x - p.x) > reach || Math.abs(a.z - p.z) > reach) continue;
        p.hp -= sp.attack * sp.aggression * dt;
        a.fight = 0.25;
      }
      if (p.hp <= 0 && p.alive) {
        p.alive = false;
        const x = Math.floor(p.x);
        const z = Math.floor(p.z);
        this.world.foods.push(makeFood(this.nextId(), "cricket", idx(x, this.soil.ground(x, z), z), "drop", 30));
        this.log(`Ants killed a ${PREDATORS[p.kind].name}`);
      } else if (!p.alive) {
        this.log(`The ${PREDATORS[p.kind].name} leaves`);
      }
    }
    this.predators = this.predators.filter((p) => p.alive);
  }

  private updateColonies(dt: number): void {
    const counts = new Map<number, Ant[]>();
    for (const a of this.ants) {
      if (!a.alive) continue;
      const list = counts.get(a.colony);
      if (list) list.push(a);
      else counts.set(a.colony, [a]);
    }
    for (const col of this.colonies) {
      const members = counts.get(col.id) ?? [];
      col.population = members.length;
      if (col.queen.alive && this.soil.isWater(col.queen.cell)) {
        col.queen.hp -= dt;
        if (col.queen.hp <= 0) this.kill(col.queen, "drowned");
        if (this.world.time - this.floodNotice > 20) {
          this.floodNotice = this.world.time;
          this.log(`Water floods the ${col.species.name} chamber`);
        }
      }
      const { hatched, starve } = lifecycle(col, dt, this.cap);
      for (let k = 0; k < starve && k < members.length; k++) {
        const victim = members[Math.floor(this.rng() * members.length)];
        if (victim) this.kill(victim, "starved");
      }
      for (let k = 0; k < hatched; k++) {
        const cell = col.chamber[Math.floor(this.rng() * col.chamber.length)] ?? col.queen.cell;
        const spot = this.soil.isSolid(cell) ? col.queen.cell : cell;
        const ant = newAnt(this.nextId(), col.id, spot, col.species, this.rng, false);
        ant.age = 0;
        assignTask(ant, col, this.world);
        this.ants.push(ant);
        col.stats.born++;
      }
    }
  }

  private updateFoods(dt: number): void {
    for (const f of this.world.foods) if (f.regen > 0 && f.amount < f.max) f.amount = Math.min(f.max, f.amount + f.regen * dt);
    this.world.foods = this.world.foods.filter((f) => f.source === "plant" || f.amount >= 0.5);
    if (!this.autoFood) return;
    this.foodTimer -= dt;
    if (this.foodTimer <= 0) {
      this.foodTimer = FOOD_INTERVAL * (0.6 + this.rng() * 0.8);
      const kind = pick(this.rng, FOOD_KINDS);
      if (this.dropFood(kind)) this.log(`Some ${kind} landed in the tank`);
    }
  }

  private updateWeather(dt: number): void {
    const weather = this.world.weather;
    if (weather === "rain") addRain(this.soil, this.rng, 2);
    if (weather === "snow") this.snow = Math.min(1, this.snow + dt * 0.03);
    else if (this.snow > 0) {
      this.snow = Math.max(0, this.snow - dt * 0.02);
      if (this.rng() < this.snow) addRain(this.soil, this.rng, 1);
    }
    flowWater(this.soil, this.rng, this.stamp, this.tick);
    if (weather === "clear") evaporate(this.soil, this.rng, this.baselineWater, 2);
  }

  private decayPheromones(): void {
    for (const c of this.colonies) {
      const p = c.pher;
      for (let i = 0; i < p.length; i++) {
        const v = p[i] ?? 0;
        if (v > 0) p[i] = v < 0.02 ? 0 : v * 0.985;
      }
    }
  }

  step(dt: number = TICK): void {
    this.tick++;
    this.world.time += dt;
    this.updateWeather(dt);
    this.navTimer -= dt;
    if (this.navTimer <= 0) {
      this.navTimer = 1;
      this.refreshNav();
    }
    this.updateAnts(dt);
    this.combat(dt);
    this.updatePredators(dt);
    this.updateColonies(dt);
    this.updateFoods(dt);
    if (this.tick % 5 === 0) this.decayPheromones();
    if (this.tick % 40 === 0) {
      for (const c of this.colonies) {
        c.history.push(c.population);
        if (c.history.length > 90) c.history.shift();
      }
    }
    if (this.tick % 20 === 0) this.ants = this.ants.filter((a) => a.alive);
  }

  snapshot(): Snapshot {
    return {
      time: this.world.time,
      weather: this.world.weather,
      predators: this.predators.length,
      foods: this.world.foods.filter((f) => f.source === "drop").length,
      water: this.soil.waterCount,
      events: this.events,
      colonies: this.colonies.map((c) => {
        const tasks: Record<Task, number> = { forage: 0, return: 0, dig: 0, haul: 0, nurse: 0 };
        for (const a of this.ants) if (a.alive && a.colony === c.id) tasks[a.task]++;
        return {
          id: c.id, speciesId: c.species.id, name: c.species.name, color: c.species.color,
          workers: c.population, brood: c.brood.length, food: c.food, excavated: c.excavated,
          queenAlive: c.queen.alive, history: [...c.history], stats: { ...c.stats }, tasks,
        };
      }),
    };
  }
}
