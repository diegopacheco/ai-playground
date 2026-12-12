<img src="public/mark.svg" width="90" alt="Afterburn wings">

# Afterburn

[Play Afterburn](https://diegopacheco.github.io/ai-playground/games/afterburn/) · [Games catalog](https://diegopacheco.github.io/ai-playground/games/)

Fly a Blender jet over a 3D version of South Lake Tahoe, California. Pick a paint color, explore the Sierra Nevada, fight drones, then land and take off again.

![The aircraft selector with the F-22 on the apron](printscreens/hangar.png)

## Run and test

Use Node.js 22.12 or later, npm, Bash, curl, lsof and a WebGL 2 browser. The exported jets and elevation grid ship with the project. Blender is only needed to change the aircraft models.

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/test-all.sh
```

Open the link printed by the start script. The game runs locally without an account or map service. The test suite uses Node and isolated headless Chromium. It checks flight, terrain, touchdown limits, takeoff, aircraft selection, paint, combat and responsive layout.

## How it works

1. Choose an aircraft and one of six colors. Drag the model to inspect it.
2. Start airborne south of the airfield. The lake lies ahead, beyond the runway.
3. Turn toward the red drones. Hold Space when the reticle turns green. Three hits clear a drone.
4. Watch altitude above ground, speed and armor. Avoid the mountain slopes.
5. Press L to move onto final approach with the gear down. Press L again to fly the approach yourself.
6. After touchdown, release the throttle to stop. Hold W and climb to take off again.

## Features and controls

The F-22 balances speed and agility. The F-16 turns fastest. The F-15 has the highest speed and armor. These ratings are game values. Each jet keeps its paint during the current session.

| Control | Action |
| --- | --- |
| Up and down | Pitch up and down |
| Left and right | Bank and turn |
| W and S | Accelerate and brake |
| Space | Fire a pulse |
| G | Raise or lower landing gear |
| L | Enter or cancel guided final approach |
| C | Switch chase and nose cameras |
| Escape | Pause or resume |

For a manual landing, lower the gear and align with the runway. Keep speed at or below 95 m/s and descent at or below 7 m/s. Touch down with wings near level. The game starts takeoff rotation at 67 m/s. On touchscreens, use View and Gear for the camera and wheels. Hold Fire to shoot. Tap Land for a guided approach. Hold + and Climb together to take off.

## Architecture

![Blender aircraft and Tahoe heights feed the hangar and world. The flight loop updates the scene rendered by Three.js.](art/architecture.png)

### Stack

- Blender 5.2 builds three aircraft with separate hull and gear meshes.
- Three.js renders the aircraft, terrain, sky, town, moving vehicles, pedestrians and deer in WebGL.
- JavaScript handles the simulation and Web Audio provides engine and pulse sounds.
- Vite serves the local files and builds a static site in `dist/`.
- Barlow and Barlow Condensed supply the local UI fonts. The diagram uses Caveat.
- Node's test runner checks the flight rules. Playwright checks the browser interactions.

### Data structures and design

- `src/main.js` keeps the selected jet, its ratings, paint and Blender scene. The preview cards render from the same models used in flight.
- `src/sim.js` updates position, pitch, bank, heading, speed, gear and landing state in steps of at most 1/90 second.
- `src/world.js` samples the elevation grid and keeps an 11 by 11 set of terrain tiles around the player. Each tile spans two game kilometers. Instanced geometry keeps trees and buildings in batches.
- `src/flight.js` updates the camera, opponents, sound and instruments. Drones fire back. Running out of armor or hitting terrain ends a flight.

### Contracts and APIs

The browser requests static files over HTTP. No backend or API credentials are needed.

| File | Contract |
| --- | --- |
| `public/f22.glb`, `public/f16.glb`, `public/f15.glb` | Binary glTF with Hull and Gear nodes. Airframe, Edge and Panel accept paint. |
| `public/tahoe.bin` | 768 by 768 signed 16-bit little-endian heights in meters, west to east in rows from north to south. |
| `public/apron.webp` | Hangar background and aircraft reflection source. The flight scene uses 3D terrain and a shader sky. |

To regenerate the models with Blender on the command path, run the following from this project.

```bash
blender --background --factory-startup --python-exit-code 1 --python art/jets.py
```

### Terrain and scope

The game uses a compressed section of the Sierra Nevada around Lake Tahoe. The terrain repeats every 24 game kilometers. A sample spans 38 game meters, and vertical relief uses a factor of 1.55. The airfield is flat for landing. The runway, buildings, traffic, trees and wildlife are fictional. Buildings and moving scenery have no collision physics. Aircraft handling uses simplified game physics.

[Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) by Mapzen, accessed December 12, 2026. The grid combines [Terrarium](https://github.com/tilezen/joerd/blob/master/docs/formats.md) tiles at zoom 11, columns 340 to 342 and rows 782 to 784. [Data attribution](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) for the United States follows.

United States 3DEP (formerly NED) and global GMTED2010 and SRTM terrain data courtesy of the U.S. Geological Survey.

## Screenshots

The opening screenshot shows the hangar. The aircraft cards change the model and its ratings. The color selector below shows a cobalt F-15.

![F-15 with cobalt paint](printscreens/paint.png)

Controls opens the reference panel. Escape during flight opens the pause menu with the same guide.

![Flight controls](printscreens/controls.png)

The chase camera shows the painted jet, the runway, the town and the lake. The red frame tracks a drone.

![Chase camera over the Tahoe valley](printscreens/flight.png)

The nose camera gives a clear view ahead while keeping the flight instruments visible.

![Forward view over the town](printscreens/nose.png)

The landing view shows the runway centerline and deployed gear. Release the throttle to brake automatically.

![Landing on the airfield](printscreens/landing.png)

## Scripts

All scripts resolve the project directory from their own location. The frontend port lives in `scripts/ports.env`.

| Script | Purpose |
| --- | --- |
| `./scripts/setup.sh` | Install the locked packages and Chromium |
| `./scripts/build-all.sh` | Build the game |
| `./scripts/build-frontend.sh` | Produce the static site |
| `./scripts/start-all.sh` | Start Vite and print the local link |
| `./scripts/status.sh` | Report the port, state and process ID |
| `./scripts/test-all.sh` | Run both suites |
| `./scripts/unit-test.sh` | Check simulation rules |
| `./scripts/e2e-test.sh` | Run the browser tests, starting the server if needed |
| `./scripts/ui.sh` | Print the link and capture the hangar in headless Chromium |
| `./scripts/stop-all.sh` | Stop the Vite process started by this project |
