import type { PieceCount } from "./puzzle/counts";

export type Sample = { readonly id: string; readonly title: string; readonly url: string };

export function thumbnail(sample: Sample): string {
  return `/samples/small/${sample.id}.jpg`;
}

export function playerColor(seat: number): string {
  return config.playerColors[seat % config.playerColors.length] ?? "#ffffff";
}

export const config = {
  appName: "jigsaw-3d",
  defaultCount: 24 satisfies PieceCount,
  samples: [
    { id: "sunset-lake", title: "Sunset lake", url: "/samples/sunset-lake.jpg" },
    { id: "golden-valley", title: "Golden valley", url: "/samples/golden-valley.jpg" },
    { id: "yosemite", title: "Yosemite", url: "/samples/yosemite.jpg" },
    { id: "golden-gate-bridge", title: "Golden Gate Bridge", url: "/samples/golden-gate-bridge.jpg" },
    { id: "lake-tahoe", title: "Lake Tahoe", url: "/samples/lake-tahoe.jpg" },
    { id: "los-angeles", title: "Los Angeles", url: "/samples/los-angeles.jpg" },
  ] satisfies readonly Sample[],
  models: {
    lamp: "/models/lamp.glb",
    mug: "/models/mug.glb",
    plant: "/models/plant.glb",
    box: "/models/puzzle_box.glb",
  },
  playerColors: ["#ffb000", "#2f9bff", "#ff4f9a", "#b6f04a", "#a06bff", "#ff5a1f", "#22e0d0", "#ffffff"],
  textures: { wood: "/textures/wood.jpg", felt: "/textures/felt.jpg" },
} as const;
