import { useEffect, useRef, useState } from "react";
import { logger } from "../logger";
import { MODEL_NAMES, loadModels } from "../render/models";
import type { CameraPreset } from "../render/stage";
import { Viewer } from "../render/viewer";
import { Simulation, type Settings, type Snapshot } from "../sim/simulation";
import type { Weather } from "../sim/types";
import type { Biome } from "../sim/vegetation";
import { EventLog } from "./EventLog";
import { DEFAULT_SETTINGS } from "./options";
import { Sidebar } from "./Sidebar";
import { StatsPanel } from "./StatsPanel";
import { TopBar } from "./TopBar";

type Loading = { readonly done: number; readonly error: string };

function sameSettings(a: Settings, b: Settings): boolean {
  return a.terrain === b.terrain && a.water === b.water && a.seed === b.seed && a.species.join() === b.species.join();
}

export function App() {
  const hostRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<Viewer | null>(null);
  const simRef = useRef<Simulation | null>(null);
  const [loading, setLoading] = useState<Loading>({ done: 0, error: "" });
  const [ready, setReady] = useState(false);
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
  const [draft, setDraft] = useState<Settings>(DEFAULT_SETTINGS);
  const [biome, setBiome] = useState<Biome>(DEFAULT_SETTINGS.biome);
  const [speed, setSpeed] = useState(1);
  const [cut, setCut] = useState(0);
  const [trails, setTrails] = useState(false);
  const [autoFood, setAutoFood] = useState(true);
  const [weather, setWeather] = useState<Weather>("clear");
  const [snap, setSnap] = useState<Snapshot | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let disposed = false;
    loadModels((done) => setLoading((l) => ({ ...l, done })))
      .then((models) => {
        if (disposed) return;
        const viewer = new Viewer(host, models);
        viewerRef.current = viewer;
        const sim = new Simulation(DEFAULT_SETTINGS);
        simRef.current = sim;
        viewer.setSim(sim);
        setSnap(sim.snapshot());
        setReady(true);
        logger.info("tank ready", { colonies: sim.colonies.length });
      })
      .catch((e: unknown) => {
        const message = e instanceof Error ? e.message : String(e);
        logger.error("model load failed", { message });
        setLoading((l) => ({ ...l, error: message }));
      });
    return () => {
      disposed = true;
      viewerRef.current?.dispose();
      viewerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const id = window.setInterval(() => {
      const sim = simRef.current;
      if (sim) setSnap(sim.snapshot());
    }, 500);
    return () => window.clearInterval(id);
  }, []);

  const build = (s: Settings) => {
    const sim = new Simulation({ ...s, biome });
    sim.autoFood = autoFood;
    simRef.current = sim;
    viewerRef.current?.setSim(sim);
    setSettings(s);
    setWeather("clear");
    setSnap(sim.snapshot());
    logger.info("tank rebuilt", { species: s.species.join(","), terrain: s.terrain, water: s.water });
  };

  const changeSpeed = (v: number) => {
    setSpeed(v);
    if (viewerRef.current) viewerRef.current.options.speed = v;
  };
  const changeWeather = (w: Weather) => {
    setWeather(w);
    simRef.current?.setWeather(w);
  };
  const changeBiome = (b: Biome) => {
    setBiome(b);
    simRef.current?.setBiome(b);
    if (viewerRef.current) viewerRef.current.options.biome = b;
  };
  const changeCut = (c: number) => {
    setCut(c);
    if (viewerRef.current) viewerRef.current.options.cut = c;
  };
  const changeTrails = (on: boolean) => {
    setTrails(on);
    if (viewerRef.current) viewerRef.current.options.trails = on;
  };
  const changeAutoFood = (on: boolean) => {
    setAutoFood(on);
    if (simRef.current) simRef.current.autoFood = on;
  };
  const camera = (p: CameraPreset) => viewerRef.current?.camera(p);

  return (
    <div className="app">
      <div className="canvas" ref={hostRef} />
      {!ready ? (
        <div className="loading">
          <img src="/logo.svg" alt="" width={72} height={72} />
          <h2>Formicarium</h2>
          {loading.error ? (
            <p className="error">Could not load the 3D models: {loading.error}</p>
          ) : (
            <>
              <p>Loading Blender models {loading.done}/{MODEL_NAMES.length}</p>
              <div className="bar"><span style={{ width: `${(loading.done / MODEL_NAMES.length) * 100}%` }} /></div>
            </>
          )}
        </div>
      ) : null}
      <TopBar time={snap?.time ?? 0} speed={speed} weather={weather} onSpeed={changeSpeed} onWeather={changeWeather} onCamera={camera} />
      <Sidebar
        draft={draft}
        dirty={!sameSettings(draft, settings)}
        biome={biome}
        autoFood={autoFood}
        cut={cut}
        trails={trails}
        onDraft={setDraft}
        onApply={() => build(draft)}
        onBiome={changeBiome}
        onFood={(k) => simRef.current?.dropFood(k)}
        onAutoFood={changeAutoFood}
        onPredator={(k) => simRef.current?.spawnPredator(k)}
        onClearPredators={() => simRef.current?.clearPredators()}
        onCut={changeCut}
        onTrails={changeTrails}
      />
      <StatsPanel colonies={snap?.colonies ?? []} onFocus={(id) => viewerRef.current?.camera("glass", id)} />
      <EventLog events={snap?.events ?? []} />
      <footer className="statusbar">
        {snap ? `${snap.colonies.reduce((s, c) => s + c.workers, 0)} ants · ${snap.foods} food piles · ${snap.predators} predators · ${snap.water} water cells` : ""}
      </footer>
    </div>
  );
}
