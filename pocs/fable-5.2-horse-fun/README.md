# Horse Fun

A 3D horse that walks, gallops and jumps across an endless trail, in the browser. The horse is a 38 bone skeleton whose legs are placed by inverse kinematics, so every planted hoof stays on the ground while the terrain rolls under it. Toggles switch the gait, the time of day, the weather and the landscape: Colorado, Arizona or Texas.

![Horse galloping in Colorado](printscreens/01-colorado-run-day.png)

## How it works

1. The React panel holds one `Settings` value: gait, jumping, time, weather and landscape.
2. The scene loop reads those settings on every animation frame.
3. The gait module says where each hoof should be for the current phase of the stride: planted and moving backward, or lifted and swinging forward.
4. The terrain module gives the ground height under each hoof.
5. The pose solver places the body over the ground, then solves a two bone IK problem per leg so the hoof lands exactly on its target.
6. The rig copies the solved angles onto 38 `THREE.Bone` objects that carry the horse meshes.
7. The world scrolls past the horse: ground, trees, cacti and rocks are redrawn from the distance travelled.
8. Sky and weather blend toward the chosen time and weather, so every toggle fades in instead of snapping.

## Architecture

![Architecture](printscreens/architecture.png)

The terrain feeds two consumers: the ground mesh that is drawn, and the pose solver that needs the height under each hoof. Both read the same function, so the hooves always match what is on screen.

## Features

* **Walk, run and jump toggles** - walk and run are exclusive, turning the active one off leaves the horse standing. Jump can be on with any of them and repeats while it is on.
* **38 bone skeleton** - spine, neck, head, jaw, ears, tail, two scapulae and four legs of five bones each, all driven every frame.
* **Inverse kinematics** - each leg is solved from the hoof target back to the hip or shoulder, so hooves do not slide or sink on slopes.
* **Three gaits** - a four beat walk, a gallop with a moment of suspension, and an idle stance, blended smoothly when toggled.
* **Day and night** - sun or moon light, sky colour and stars.
* **Sunny, rain and snow** - rain streaks lean with the speed of the horse, snow drifts and slowly covers the ground.
* **Three landscapes** - Colorado with pines and snow capped mountains, Arizona with mesas and saguaros, Texas with prairie, oaks and bluebonnets.
* **X-ray bones** - a toggle fades the body and draws all 38 bones and joints on top, so the skeleton and the IK can be watched while the horse moves.
* **Orbit camera** - drag to look around the horse, scroll to zoom.

## Stack

* **TypeScript 7** - strict types for the bones, gaits and settings.
* **Bun 1.4** - install, scripts and the test runner.
* **Vite 8** - dev server and production build.
* **React 19** - the toggle panel and the settings state.
* **three.js** - the only 3D library: bones, meshes, lights and the WebGL renderer.

TanStack is part of the stack but is not used: the app has no routes, no server data, no forms and no tables.

## Contracts

There is no backend and no REST API. The one contract is the `Settings` value passed from the panel to the scene, defined in `src/features/settings/types.ts`:

| Field | Values | Effect |
|---|---|---|
| `gait` | `idle`, `walk`, `run` | Stride length, cadence and footfall order |
| `jumping` | `true`, `false` | Repeats a jump while it is on |
| `time` | `day`, `night` | Light, sky colour and stars |
| `weather` | `sunny`, `rain`, `snow` | Particles, fog and snow cover |
| `landscape` | `colorado`, `arizona`, `texas` | Terrain shape, colours and props |
| `xray` | `true`, `false` | See-through body with the bones drawn on top |

## Key data structures and design decisions

* **`BONES`** in `src/features/horse/bones.ts` is the single list of 38 bones: name, parent, offset from the parent and tip. The rig, the forward kinematics and the tests all read this one list.
* **The pose is pure math.** `solvePose` takes a gait, a phase, a jump progress and a ground function and returns one angle per bone. It does not touch three.js, which is why it is tested without a browser.
* **The horse moves in its side plane.** Every bone rotates about the sideways axis only. This keeps the IK exact and analytic: one law of cosines per leg, no iteration.
* **Legs are solved in two steps.** The cannon, pastern and hoof angles come from the gait. That fixes where the hock or knee must be, and the upper two bones are solved to reach it. Front legs bend backward at the elbow, hind legs forward at the stifle.
* **A planted hoof never slides.** During stance the hoof target moves backward exactly as fast as the body moves forward. A test pins this.
* **The horse stays at the origin and the world scrolls.** The ground mesh snaps to its grid and is only rebuilt when the horse crosses a grid cell, so the trail is endless without moving the camera.
* **The horse is built from rigid tapered segments attached to the bones**, not a skinned mesh. Each bone carries a cone shaped shaft with a ball at each joint, thick at the shoulder and haunch and slim at the cannon. It keeps the code small and has no model file to load.
* **The X-ray bones hang on the same bones as the body.** They need no update code of their own, they move because the skeleton moves.

## How to run

```bash
./scripts/setup.sh
./scripts/start-all.sh
./scripts/ui.sh
```

Tests:

```bash
./scripts/test-all.sh
```

The 25 unit tests cover the skeleton (38 bones, parent order, leg chains), the IK solver (reach, bend side, out of reach), the gaits (no sliding, footfall pattern), the pose (planted hooves on flat and sloped ground, jump), the rig (one three.js bone per skeleton bone, X-ray on and off) and the terrain (gentle trail, distinct landscapes, snow cover).

## Printscreens

### Run, Colorado, day

![Run in Colorado](printscreens/01-colorado-run-day.png)

The gallop, with the tail streaming back with the speed. Pines and grey boulders scroll past, with snow on the far ridge.

### Walk, Arizona

![Walk in Arizona](printscreens/02-arizona-walk.png)

The four beat walk on red sand. Mesas with banded cliffs and saguaros fill the background.

### Jump, Texas

![Jump in Texas](printscreens/03-texas-jump.png)

Run and jump are both on. The horse is in the air and its shadow is on the prairie below. The blue cones are bluebonnets.

### Night

![Night in Texas](printscreens/04-texas-night.png)

Night turns the sun into moonlight, darkens the sky and brings out the stars.

### Rain

![Rain in Arizona](printscreens/05-arizona-rain.png)

Rain greys the sky, pulls the fog in and draws streaks that lean backward because the horse is running into them.

### Snow

![Snow in Colorado](printscreens/06-colorado-snow.png)

Snow falls slowly and the ground turns white over a few seconds.

### X-ray bones

![X-ray bones](printscreens/07-xray-bones.png)

The X-ray toggle is on during a gallop. The body is see-through, the white shafts are the 38 bones and the blue dots are their joints. The leg chains show the IK result: shoulder, elbow, knee, fetlock and hoof.

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs dependencies and prepares the app |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-frontend.sh` | Builds the frontend |
| `./scripts/start-all.sh` | Starts every service and prints the full link of each one |
| `./scripts/status.sh` | Shows every service port as UP or DOWN |
| `./scripts/test-all.sh` | Runs every test suite |
| `./scripts/unit-test.sh` | Runs the unit tests |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops every service |

Ports are declared in `scripts/ports.env`.

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/status.sh
./scripts/ui.sh
./scripts/stop-all.sh
```
