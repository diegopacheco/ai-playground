<p align="center"><img src="public/logo.svg" width="120" alt="Jigsaw 3D logo"/></p>

# Jigsaw 3D

[Play Jigsaw 3D](https://diegopacheco.github.io/ai-playground/games/jigsaw-3d/) · [Games catalog](https://diegopacheco.github.io/ai-playground/games/#puzzle)

Upload any picture and it is cut into a real 3D jigsaw puzzle on a cozy wooden table: 8, 24, 52, 100 or 1000 thick, beveled pieces with true tab and blank cuts. Drag each piece onto its spot, watch the progress bar fill as every piece snaps home, or press **Auto solve** and watch the whole puzzle fly into place. Turn on **Fourfold turns** and pieces arrive rotated in any of four directions, so you must turn them upright too. Share a link and everyone who opens it solves the same puzzle together, on a computer or a phone, with no backend.

## How it works

1. The picture is checked, decoded and center cropped to the grid shape closest to the chosen piece count, keeping the pieces square.
2. `puzzle/` builds a seeded set of cuts: every inner edge gets one random tab, and both neighbours share the exact same curve so they fit.
3. Each piece outline is built from cubic Bezier tab curves, then extruded by three.js into a beveled 3D piece whose top face maps back to its own part of the picture.
4. Pieces are scattered around a wooden tray on a felt mat, with a faint ghost of the picture inside the tray.
5. Dragging lifts the piece; dropping it near its spot (and upright, with fourfold turns) snaps it in with a click and a sparkle, and the progress bar counts it.
6. Auto solve flies the remaining pieces home in arcs, frame first, counting each one as it lands; the last piece fires confetti and a finale card.
7. **Play together** puts a room id in the link. Browsers that open it find each other through public relays, then talk directly over WebRTC and exchange every move.
8. The table props, wood and felt textures and the first two sample pictures are made by Blender scripts in `art/`. The other four are photos from Wikimedia Commons.

## Architecture

![Architecture](docs/architecture.png)

## Features

* **Any picture**: upload, drop a file anywhere on the table, or pick one of 6 samples: sunset lake, golden valley, Yosemite, Golden Gate Bridge, Lake Tahoe and Los Angeles.
* **Camera**: take a photo in the page, retake it if you want, and cut it. The camera is switched off as soon as the window closes.
* **Play together**: share a link, each player is asked for a name every time they join, and all see the same pieces move live. A piece held by one player cannot be taken by another.
* **Player colors**: each player gets a color on joining. The piece a player holds has a border in that color for everyone, until it is dropped or snaps in. The same color is next to the name in the panel.
* **Your table stays**: the person who shares the link keeps the table in `localStorage`, so closing the tab does not lose it.
* **Phone layout**: taller table with bigger pieces, one finger to drag, two fingers to zoom and turn, options in a sheet.
* **5 sizes: 8, 24, 52, 100, 1k**: from a quick warm up to a real 1000 piece session; 1000 pieces cut in under a second and run at 60 fps.
* **Real 3D pieces**: extruded, beveled cardboard with shadows, so the table feels physical when you orbit and zoom.
* **Snap and count**: a piece locks in only on its own spot, and the progress bar, percent and timer update on every fit.
* **Auto solve**: solves everything left, frame first, and still counts each piece so you can watch the bar fill.
* **Fourfold turns**: pieces start turned 0, 90, 180 or 270 degrees; click to turn, and they only snap when upright.
* **Ghost image**: a faint guide inside the tray, toggled off for a harder game.
* **Finale**: confetti, a fanfare and a card with time, pieces placed by hand and by auto solve.
* **Sound**: a soft synthesized click per fit, no audio files.

## Stack

* **TypeScript 7 + Bun**: strict types and one fast tool for install, tests and scripts.
* **React 19.3**: the panel, progress dock and finale, fed by a `useSyncExternalStore` snapshot of the engine.
* **Vite 8**: dev server and production build.
* **three.js 0.187**: renderer, extruded piece geometry, GLB loading, shadows and orbit camera.
* **Trystero 0.27**: connects browsers over WebRTC without a server of our own; loaded only when a table is shared.
* **Blender 5.2 (Python)**: models the lamp, mug, plant and puzzle box, bakes the wood and felt textures and renders two sample pictures.
* **Playwright**: end to end tests that drag real pieces with the mouse in Chrome.

## Contracts

There is no backend. The app is a static site. The UI calls the engine:

| Call | What it does |
|---|---|
| `engine.start({ picture, count, rotation, tall, seed, state })` | Cuts a puzzle from a seed, and puts the pieces where `state` says |
| `engine.autoSolve()` | Flies every remaining piece home |
| `engine.setGhost(on)` / `engine.setMuted(on)` | Toggles the guide image and sound |
| `engine.subscribe(fn)` / `engine.getSnapshot()` | Phase, placed, total, by hand, timer, picture name |
| `engine.onAction` / `engine.apply(action, peer)` | A move made here / a move made by another player |

Players send each other these messages, all checked by `src/net/messages.ts` before use:

| Message | What it carries |
|---|---|
| `hello` | Player name, seat (which gives the color) and which puzzle they have |
| `ask` | Request for the newer puzzle of another player |
| `game` | Seed, piece count, picture and the state of every piece |
| `act` | One move: `move`, `drop`, `turn`, `place` or `solve` |

Browser storage:

| Key | What it holds |
|---|---|
| `jigsaw-3d.name` | Your last name used, filled in when you are asked again |
| `jigsaw-3d.table` | The room id and puzzle state, only for the person who shared the link |
| `jigsaw-3d.photo` | The uploaded or camera photo of that table |

## Key data structures and design decisions

* `Puzzle` is an immutable value: `board`, shared `EdgeSet`, `pieces` (home, position, quarter turns, placed) and a draw `order`. Every rule (`dropPiece`, `rotatePiece`, `placePiece`, `solveOrder`, `progress`) is a pure function, so all the game logic is unit tested without a browser.
* `EdgeSet` stores one edge per grid line, not per piece, which is why neighbours always fit.
* The grid is picked by a cost function that trades crop against count miss, so a 52 piece request on a 3:2 photo becomes 9 x 6 = 54 square pieces instead of 4 x 13 slivers. The panel says so when it happens.
* Snapping requires the piece to be upright, which is all fourfold turns needs on top of the base rules.
* The engine owns three.js; React never touches meshes. The engine exposes a probe on `window.jigsawProbe` that the e2e tests use to find pieces on screen.
* No player is the server. Everyone holds the whole puzzle, so the game goes on when the person who shared the link leaves.
* Each puzzle has a rank: how many times the table was cut again, then its id, then pieces placed. The higher rank wins, so all players end on the same puzzle even when two press shuffle together.
* A puzzle is rebuilt from its seed, so only the piece states travel. A photo is shrunk to 2400 px and sent once per player.
* Large puzzles are cut in batches across frames with a progress overlay, and use fewer bevel segments, so 1000 pieces stay smooth.

## How to run

```bash
./scripts/setup.sh
./scripts/start-all.sh
./scripts/ui.sh
```

To play with people on other devices, use the [published game](https://diegopacheco.github.io/ai-playground/games/jigsaw-3d/), or host `dist/` in any folder of a static site with https. Browsers only allow the camera and the player connections on https or localhost.

Tests:

```bash
./scripts/test-all.sh
```

Rebuild the Blender assets (needs Blender installed):

```bash
./scripts/build-models.sh
```

## Printscreens

**The table.** A fresh 24 piece puzzle from the sunset sample: pieces scattered on the felt, the wooden tray with the ghost image, and the Blender lamp, plant, mug and puzzle box (with your picture on the lid).

![Table](printscreens/01-table.png)

**Drag and snap.** Seven pieces placed by hand along the top edge; the progress bar shows 7 of 24 (29%) and the timer runs.

![Drag and snap](printscreens/02-drag-and-snap.png)

**Fourfold turns.** The golden valley sample at 52 pieces (cut as 9 x 6 = 54, explained under the chips) with pieces arriving rotated in four directions.

![Fourfold turns](printscreens/03-fourfold-turns.png)

**Close up in 3D.** Zoomed and orbited with the right mouse button: thick beveled pieces, the placed top edge locked in the tray, and the ghost guide below.

![Close up](printscreens/04-close-up-3d.png)

**1000 pieces.** The 1k option, cut as 40 x 25 exactly, laid out around the tray.

![Thousand pieces](printscreens/05-thousand-pieces.png)

**Auto solve.** Pieces fly home frame first, and the progress bar counts each one as it lands.

![Auto solve](printscreens/06-auto-solve.png)

**Solved.** Confetti, the camera glides to a top view, and the finale card shows pieces, time, by hand and auto counts.

![Solved](printscreens/07-solved.png)

**Playing together.** Ana shared the link; Bob joined from a phone. The panel has the link and the names. Each held piece has the color of the player who holds it.

![Together](printscreens/08-together.png)

**On a phone.** The invite asks for a name, the same table in the phone layout, and the camera (a test video stream here).

<p>
<img src="printscreens/09-phone-invite.png" width="260" alt="Invite on a phone"/>
<img src="printscreens/10-phone-together.png" width="260" alt="Shared table on a phone"/>
<img src="printscreens/11-phone-camera.png" width="260" alt="Camera on a phone"/>
</p>

## Photo sources

All four are free to use without credit.

| Picture | Source | License |
|---|---|---|
| Yosemite | [Yosemite Valley](https://commons.wikimedia.org/wiki/File:Yosemite_Valley_(Unsplash).jpg) | CC0 |
| Golden Gate Bridge | [Seen from Battery Spencer](https://commons.wikimedia.org/wiki/File:Golden_Gate_Bridge_in_2012_as_seen_from_Battery_Spencer.jpg) | CC0 |
| Lake Tahoe | [Emerald Bay](https://commons.wikimedia.org/wiki/File:Emerald_Bay,_Lake_Tahoe,_California._2015.jpg) | CC0 |
| Los Angeles | [San Gabriel Mountains and skyline](https://commons.wikimedia.org/wiki/File:San_Gabriel_Mtns_%26_Los_Angeles_Skyline_(3699427354).jpg) | Public domain |

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs dependencies and prepares the app |
| `./scripts/build-all.sh` | Builds every part of the app (Blender assets when Blender is present, then the frontend) |
| `./scripts/build-models.sh` | Rebuilds the GLB models, textures and the two Blender sample pictures |
| `./scripts/build-frontend.sh` | Type checks and builds the frontend |
| `./scripts/start-all.sh` | Starts the app and prints its full link |
| `./scripts/status.sh` | Shows the app port as UP or DOWN |
| `./scripts/test-all.sh` | Runs every test suite |
| `./scripts/unit-test.sh` | Runs the unit tests |
| `./scripts/e2e-test.sh` | Builds and runs the Playwright tests against a preview server |
| `./scripts/printscreens.sh` | Retakes the printscreens in `printscreens/` |
| `./scripts/ui.sh` | Opens the UI in the browser |
| `./scripts/stop-all.sh` | Stops the app |

Ports are declared in `scripts/ports.env`.

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/status.sh
./scripts/ui.sh
./scripts/stop-all.sh
```
