import type { PieceCount } from "./puzzle/counts";

export type Sample = { readonly id: string; readonly title: string; readonly url: string };

export const config = {
  appName: "jigsaw-3d",
  defaultCount: 24 satisfies PieceCount,
  samples: [
    { id: "sunset-lake", title: "Sunset lake", url: "/samples/sunset-lake.jpg" },
    { id: "golden-valley", title: "Golden valley", url: "/samples/golden-valley.jpg" },
  ] satisfies readonly Sample[],
  models: {
    lamp: "/models/lamp.glb",
    mug: "/models/mug.glb",
    plant: "/models/plant.glb",
    box: "/models/puzzle_box.glb",
  },
  textures: { wood: "/textures/wood.jpg", felt: "/textures/felt.jpg" },
} as const;
