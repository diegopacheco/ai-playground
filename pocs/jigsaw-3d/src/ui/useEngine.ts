import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { Engine, type EngineProbe, type Snapshot } from "../game/engine";

declare global {
  interface Window {
    jigsawProbe?: () => EngineProbe;
  }
}

const IDLE: Snapshot = { phase: "idle", placed: 0, total: 0, byHand: 0, cut: 0, cols: 0, rows: 0, startedAt: 0, finishedAt: 0, pictureName: "", rotation: false };
const noop = (): (() => void) => () => undefined;

export function useEngine(): { readonly hostRef: React.RefObject<HTMLDivElement | null>; readonly engine: Engine | undefined; readonly snapshot: Snapshot } {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [engine, setEngine] = useState<Engine | undefined>(undefined);
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const created = new Engine(host);
    setEngine(created);
    window.jigsawProbe = () => created.probe();
    return () => {
      window.jigsawProbe = undefined;
      created.dispose();
    };
  }, []);
  const snapshot = useSyncExternalStore(engine?.subscribe ?? noop, engine?.getSnapshot ?? (() => IDLE));
  return { hostRef, engine, snapshot };
}
