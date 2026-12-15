import { Vector3 } from "three";
import { xOf, yOf, zOf } from "../sim/grid";
import { TICK, type Simulation } from "../sim/simulation";
import type { Biome } from "../sim/vegetation";
import { AntsView } from "./antsView";
import { wx, wy, wz } from "./coords";
import type { Models } from "./models";
import { PredatorsView } from "./predatorsView";
import { PropsView } from "./propsView";
import { SoilView } from "./soilView";
import { Stage, type CameraPreset } from "./stage";
import { Interp } from "./interp";
import { buildTank } from "./tank";
import { TrailsView } from "./trailsView";
import { WeatherView } from "./weatherView";

export type ViewOptions = { speed: number; cut: number; trails: boolean; biome: Biome };

const MAX_STEPS_PER_FRAME = 24;
const SIM_BUDGET_MS = 8;

export class Viewer {
  readonly options: ViewOptions = { speed: 1, cut: 0, trails: false, biome: "meadow" };
  private readonly stage: Stage;
  private readonly soil: SoilView;
  private readonly ants: AntsView;
  private readonly props: PropsView;
  private readonly predators: PredatorsView;
  private readonly weather: WeatherView;
  private readonly trails: TrailsView;
  private readonly interp = new Interp();
  private sim: Simulation | undefined;
  private frame = 0;
  private last = performance.now();
  private acc = 0;
  private time = 0;
  private readonly onResize = () => this.stage.resize();

  constructor(host: HTMLElement, models: Models) {
    this.stage = new Stage(host);
    this.stage.scene.add(buildTank());
    this.soil = new SoilView(this.stage.scene);
    this.ants = new AntsView(this.stage.scene, models);
    this.props = new PropsView(this.stage.scene, models);
    this.predators = new PredatorsView(this.stage.scene, models);
    this.weather = new WeatherView(this.stage.scene);
    this.trails = new TrailsView(this.stage.scene);
    window.addEventListener("resize", this.onResize);
    this.frame = requestAnimationFrame(this.loop);
  }

  setSim(sim: Simulation): void {
    this.sim = sim;
    this.predators.clear();
    this.ants.reset(sim);
    this.acc = 0;
  }

  camera(p: CameraPreset, colony?: number): void {
    const col = colony === undefined ? undefined : this.sim?.colonies[colony];
    const cell = col?.queen.cell;
    this.stage.preset(p, cell === undefined ? undefined : new Vector3(wx(xOf(cell) + 0.5), wy(yOf(cell)) + 0.5, wz(zOf(cell))));
  }

  private readonly loop = (now: number) => {
    this.frame = requestAnimationFrame(this.loop);
    const dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    this.time += dt;
    const sim = this.sim;
    if (!sim) {
      this.stage.render(dt);
      return;
    }
    this.acc += dt * this.options.speed;
    const deadline = performance.now() + SIM_BUDGET_MS;
    let steps = 0;
    while (this.acc >= TICK && steps < MAX_STEPS_PER_FRAME && performance.now() < deadline) {
      this.interp.capture(sim.ants);
      this.interp.capture(sim.predators);
      sim.step(TICK);
      this.acc -= TICK;
      steps++;
    }
    if (this.acc >= TICK) this.acc = 0;
    this.interp.alpha = Math.min(1, this.acc / TICK);
    const { cut, trails, biome } = this.options;
    this.stage.setWeather(sim.world.weather);
    this.soil.update(sim.soil, { cut, biome, snow: Math.round(sim.snow * 20) / 20 });
    const animTime = this.options.speed === 0 ? 0 : this.time * Math.min(2, this.options.speed);
    this.ants.update(sim, cut, animTime, this.interp);
    this.props.update(sim, cut, biome);
    this.predators.update(sim, animTime, this.interp);
    this.weather.update(sim.world.weather, dt, this.time);
    this.trails.update(sim, trails, cut, dt);
    this.stage.render(dt);
  };

  dispose(): void {
    cancelAnimationFrame(this.frame);
    window.removeEventListener("resize", this.onResize);
    this.stage.dispose();
  }
}
