import { useEffect, useRef } from "react";
import type { Settings } from "../settings/types";
import { createScene, type SceneHandle } from "./createScene";

type SceneCanvasProps = { readonly settings: Settings };

export function SceneCanvas({ settings }: SceneCanvasProps) {
  const container = useRef<HTMLDivElement>(null);
  const handle = useRef<SceneHandle | null>(null);
  const latest = useRef(settings);

  useEffect(() => {
    if (!container.current) return;
    const scene = createScene(container.current, latest.current);
    handle.current = scene;
    return () => {
      scene.dispose();
      handle.current = null;
    };
  }, []);

  useEffect(() => {
    latest.current = settings;
    handle.current?.setSettings(settings);
  }, [settings]);

  return <div ref={container} className="scene" />;
}
