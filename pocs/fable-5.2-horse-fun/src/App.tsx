import { useState } from "react";
import { Controls } from "./features/controls/Controls";
import { SceneCanvas } from "./features/scene/SceneCanvas";
import { INITIAL_SETTINGS, type Settings } from "./features/settings/types";

export function App() {
  const [settings, setSettings] = useState<Settings>(INITIAL_SETTINGS);
  return (
    <main className="app">
      <SceneCanvas settings={settings} />
      <Controls settings={settings} onChange={setSettings} />
    </main>
  );
}
