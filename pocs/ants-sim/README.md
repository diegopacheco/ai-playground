<p align="center"><img src="public/logo.svg" width="110" alt="Formicarium logo"/></p>

<h1 align="center">Formicarium</h1>

Formicarium is a 3D ant colony simulator that runs in the browser. You look through the glass of an ant farm and see the layers of earth: topsoil, loam, sand, clay, gravel and bedrock. Up to 6 ant species dig real tunnels, forage for food, raise brood, fight each other and fight predators. You can change the landscape, the water, the vegetation and the weather while it runs. Every creature, food and plant is a low poly model built with a Blender Python script.

## How it works

1. The tank is a voxel grid of 96 x 56 x 20 cells. Each cell is air, water or one soil type, and each soil type has its own hardness and soak rate.
2. Every colony starts with a queen, 18 workers and a short shaft and chamber dug against the front glass.
3. Each ant is an agent. When it finishes a task it picks a new one with a response threshold rule: hunger pulls it to forage, and a nest smaller than the population needs pulls it to dig.
4. Diggers remove soil cells next to them. Soft sand goes fast, clay is slow, bedrock never goes. They carry each pellet out and drop it near the entrance, which builds a mound.
5. Foragers walk the surface, smell food within 12 cells, and lay a pheromone trail on the way home. Other foragers follow it.
6. Ants find home with a breadth first search distance field per colony, recomputed every second as the tunnels change.
7. Water is a cellular automaton. Rain drops fall, flow into tunnel entrances, flood chambers, drown ants and soak into sand and loam. Clay holds water, so ponds stay full.
8. The queen turns stored food into eggs. Brood hatches after a set time. Workers eat food every second, so a colony without food starves.
9. The render layer reads the sim state each frame. The soil is a face culled mesh and the ants are instanced meshes with a leg wiggle shader.

## Architecture

<img src="art/architecture.png" width="700" alt="Architecture diagram"/>

## Features

* Glass ant farm with a wood frame, so the tunnels against the glass are visible the way they are in a real one.
* Visible strata: topsoil, loam, sand, clay, gravel pebbles, sand and clay lenses, bedrock. The layers change how fast ants dig.
* 8 species to pick from, up to 6 at once: Black Garden, Red Fire, Leafcutter, Carpenter, Army, Red Harvester, Honeypot and Bullet ants. Each has its own size, speed, digging, aggression, food tastes and lifespan.
* Self regulating nests: digging stops when the nest volume matches the population, as measured in real ant colonies.
* Food you can drop: sugar, apple, seeds, cricket, leaf and berries. Random food can also fall from above.
* Vegetation biomes: meadow, forest, desert and jungle. Leafy plants feed leafcutter ants and grow back.
* Landscape options: flat, rolling hills or a valley, with no water, a pond or a stream.
* Weather: sun, rain and snow. Rain floods tunnels, snow slows ants and covers the ground, and melting snow turns into water.
* Predators: wolf spider, ground beetle, lizard and antlion pit. Aggressive species fight back and can kill them, and a dead predator becomes food.
* Colony wars: ants of different colonies fight when they meet, and the dead become food for others.
* Speed control: pause, slow, 1x, 2x, 4x and 8x.
* See inside: a cutaway slider removes rows from the front to show the tunnels behind the glass. A toggle shows pheromone trails.
* Colony cards with workers, brood, food, dug volume, a task bar, a population sparkline and causes of death. Click a card to fly the camera to that nest.

## Stack

* TypeScript 7, strict mode: typed sim and render code.
* Bun 1.4: install, run and test.
* Vite 8: dev server and build.
* React 19.3: the control panels.
* three.js 0.187: WebGL rendering, GLTF loading, orbit camera.
* Blender 5.2: builds all 22 models from code in `art/models.py` and exports GLB.

## Contracts

There is no backend and no HTTP API. The contract between the sim and the UI is `Simulation` in `src/sim/simulation.ts`:

| Method | What it does |
|---|---|
| `new Simulation(settings)` | Builds a tank from species, terrain, water, biome and seed |
| `step(dt)` | Advances the world by one tick of 0.05 s |
| `setWeather(w)` | Sets clear, rain or snow |
| `setBiome(b)` | Replaces the plants live |
| `dropFood(kind)` | Drops a food pile on a random surface cell |
| `spawnPredator(kind)` | Adds a spider, beetle, lizard or antlion |
| `snapshot()` | Returns the colony numbers and event log for the UI |

## Data structures and design decisions

* `Soil.cells` is a `Uint8Array` with one byte per cell, indexed `x + NX*z + NX*NZ*y`. A `top` array caches the ground height per column, so the "is this ant underground" check is cheap.
* Navigation uses 2 kinds of distance fields: one exit field to the surface, shared by all colonies, and one home field per colony to its chamber. Ants walk downhill on them, so pathing costs O(1) per step.
* Food pheromones are a `Float32Array` per colony that evaporates every 5 ticks.
* Task choice uses the response threshold model. Each ant has its own random thresholds, so the work splits across the colony without a central planner.
* The sim has no three.js import. It is tested headless with `bun test`, and the renderer only reads it.
* The soil mesh only emits faces that touch air. An instanced cube per cell showed seams on the glass, and the face culled mesh fixed that.
* All models are built by code in Blender, so they can be changed and re-exported with one script.

## How to run

```bash
./scripts/setup.sh
./scripts/start-all.sh
./scripts/ui.sh
```

Open http://localhost:5291. To rebuild the Blender models, run `./scripts/build-models.sh` (Blender must be installed). To run the tests, run `./scripts/test-all.sh`.

## Printscreens

### Glass view
<img src="printscreens/glass.png" width="900" alt="Glass view"/>

The default view, looking through the front glass. Four colonies dig shafts and chambers against the glass, and you can see the strata from the grass down to bedrock. The right panel shows each colony's workers, brood, food, dug volume and population curve.

### Nest close up
<img src="printscreens/nest-closeup.png" width="900" alt="Nest close up"/>

Clicking a colony card flies the camera to its chamber. The big ant is the queen, the white shapes are brood that grow as they develop, and workers carry soil pellets and food.

### Rain and predators
<img src="printscreens/rain-predators.png" width="900" alt="Rain and predators"/>

The orbit view in the rain, with a spider, a lizard and a beetle. Rain water collects on the surface and runs into the tunnels, the pond is at the back, and the event log reports kills and arrivals.

### Cutaway and trails
<img src="printscreens/cutaway-trails.png" width="900" alt="Cutaway with trails"/>

The surface camera with the cutaway slider at 1 row and pheromone trails on. Soil mounds pile up around the entrances, and foragers walk between the food and the nests.

### Desert in snow
<img src="printscreens/desert-snow.png" width="900" alt="Desert biome in snow"/>

The vegetation switched live to desert, with cactus, dry shrubs and rocks, under snow. Snow covers the ground, the ants slow down and most of them stay inside.

### Six colonies, jungle, valley and stream
<img src="printscreens/six-colonies-jungle-stream.png" width="900" alt="Six colonies"/>

A new tank with 6 species, a valley, a stream and jungle plants. The colony cards scroll to show all 6.
