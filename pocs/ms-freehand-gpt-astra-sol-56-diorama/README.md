![Brasil em Miniatura](assets/logo.svg)

# Small worlds. Alma brasileira.

A Brazil pixel-art diorama collection, drawn entirely in the browser. Explore Rio de Janeiro, the Amazon rainforest, and Salvador as living miniature worlds. Change the light, discover landmarks, and save a little piece of Brazil as a postcard.

![Rio de Janeiro in daylight](printscreens/rio-day.png)

Rio brings together Christ the Redeemer, hillside homes, Sugarloaf Mountain with a moving cable car, a beachfront skyline, Copacabana’s wave-pattern promenade, and sailboats.

## How it works

Open `index.html` in a browser. Nothing needs to be served or downloaded.
Choose a destination below the scene. Drag to pan, scroll to zoom, or use the camera buttons.
Choose Daylight, Golden hour, or Nightfall to change the scene’s palette.
Click a landmark label to read its story. The pin button hides the labels.
Pause the moving water, birds, palms, cable car, and boats with the playback button.
Save postcard downloads a 1680 × 1120 PNG, including the destination title.
The scenes are artistic interpretations, not geographically accurate maps.

## Architecture

![Hand-drawn architecture: world definitions, pixel renderer, browser controls, and local postcard export](assets/architecture.svg)

`src/world.js` owns destination data, deterministic terrain, landmark descriptions, and camera limits. `src/renderer.js` projects that data into pixel-art polygons on Canvas 2D. `src/app.js` connects the controls to the renderer and exports PNG postcards. `index.html` and `src/style.css` provide the responsive collection page.

## Features

- **Three distinct places:** Rio’s coast, Amazon river communities, and Salvador’s colorful historic streets.
- **Three lighting palettes:** daylight, golden hour, and night, with lit windows and Amazon fireflies.
- **Living scenery:** water glints, drifting boats, flying birds, palm movement, and Rio’s cable car.
- **Nine landmark stories:** short descriptions of the real places that inspired the artwork.
- **Camera controls:** bounded drag-to-pan and zoom, with a one-click reset.
- **Local PNG export:** save the current scene and lighting without uploading anything.
- **Accessible controls:** named buttons, selected states, keyboard navigation, native dialogs, and reduced-motion support.
- **Offline by design:** no CDN, web fonts, API calls, accounts, or runtime packages.

## Stack

- **Browser JavaScript:** three small, separate files without a framework or bundler.
- **Canvas 2D:** deterministic isometric pixel art with a fixed 840 × 500 drawing surface.
- **HTML and CSS:** responsive layout, native dialogs, and local system fonts.
- **Node.js and npm:** development checks and tests only, verified on Node.js 24.
- **Playwright 1.65.2:** headless Chromium interaction checks and viewport-only screenshots.
- **Bash:** portable operational scripts with no background services.

The app uses browser JavaScript rather than the server-side Node.js/TypeScript/Express stack because it has no backend. It has zero runtime dependencies; Playwright is a development dependency.

## Contracts and design

There is no HTTP API, server, database, or persistence. All user actions remain local to the page. Reloading returns to Rio in daylight.

| Boundary | Contract |
|---|---|
| `BrasilWorld.scenes` | Three destinations, each with an ID, title, coordinates, and three landmark records |
| Landmark | Name, world-space `x`, `y`, `z`, description, and location note |
| `BrasilWorld.terrain(id, x, y)` | A terrain kind and nonnegative integer height |
| `BrasilWorld.random(x, y, seed)` | A repeatable number in `[0, 1)` so scenery stays stable |
| `DioramaRenderer.state` | Destination, lighting, zoom, pan offsets, and playback state |
| `DioramaRenderer.draw(seconds)` | Draw the scene at an explicit animation time |
| Export | Local `brasil-{destination}-{lighting}.png`, 1680 × 1120 pixels |

The painter’s algorithm orders objects by depth. Columns and cuboids form the terrain and buildings; small polygons add foliage, people, and water details. A seeded function keeps trees and houses from changing as animation advances. Animation is capped near 11 frames per second to keep the pixel-art movement gentle. Hidden tabs stop advancing the scene, and reduced-motion preferences start playback paused.

### Keyboard and pointer controls

| Input | Action |
|---|---|
| Drag the scene | Pan within bounded limits |
| Scroll over the scene | Zoom from 70% to 160% |
| `+` or `-`, with canvas focused | Zoom in or out |
| Arrow keys, with canvas focused | Pan |
| `Home` or `0`, with canvas focused | Reset camera |
| `Escape` | Close the information dialog |
| Tab, Enter, Space | Use the page controls |

## Run and test

To view the artwork, open `index.html`. No installation is required.

To install the development tools and run checks:

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/test-all.sh
```

The build validates JavaScript syntax and required frontend assets. The checked-in HTML is the distributable, so there is no generated build directory. Tests cover terrain, stable generation, camera limits, offline loading, all destinations and lighting palettes, landmark dialogs, drag and reset, zoom bounds, reduced motion, PNG downloads, focus restoration, and mobile overflow.

## Printscreens

Screenshots contain only the app viewport, captured in headless Playwright Chromium. The first screenshot above shows the Rio opening view.

### Golden hour

![Rio at golden hour](printscreens/rio-sunset.png)

Warm colors tint Rio’s mountains, promenade, sand, and water. The selected lighting control reflects the current palette.

### Nightfall

![Rio after nightfall](printscreens/rio-night.png)

A dark green sky, moon, stars, and warm windows change the coastal scene’s mood.

### Amazônia

![Amazon forest and riverside homes](printscreens/amazon.png)

A winding river cuts through layered forest. Stilt homes, wooden docks, and a riverboat replace Rio’s skyline.

### Salvador

![Salvador streets and the bay](printscreens/salvador.png)

Pastel homes with tiled roofs surround the historic center and its blue church. The bay remains visible along the front edge.

### Mobile

![Mobile postcard collection](printscreens/mobile.png)

The same artwork and controls fit a narrow viewport. Destination cards remain available below the scene.

## Limitations

The camera pans and zooms a fixed isometric view; it does not rotate. The artwork is stylized and uses a low-resolution canvas rather than a geographically accurate 3D model. The page uses local fonts, so typography can vary by operating system. Touch supports one-finger panning and button-based zoom, not pinch gestures. Chromium is tested; Safari and Firefox are not verified.

## Scripts

All scripts live in `scripts/` and resolve the app root from their own location, so they work from any working directory.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs locked test dependencies and Playwright Chromium |
| `./scripts/build-all.sh` | Runs the frontend build checks |
| `./scripts/build-frontend.sh` | Checks JavaScript syntax and required frontend assets |
| `./scripts/start-all.sh` | Validates the app and prints its complete offline file link |
| `./scripts/status.sh` | Reports whether the offline entry point is ready |
| `./scripts/test-all.sh` | Runs unit tests followed by browser tests |
| `./scripts/unit-test.sh` | Runs the deterministic world and camera tests |
| `./scripts/e2e-test.sh` | Runs headless browser tests and refreshes screenshots |
| `./scripts/ui.sh` | Opens the offline entry point in the default browser |
| `./scripts/stop-all.sh` | Reports that there are no services to stop |

No ports are declared because this app runs directly from disk. There is no server to start or stop, and no `ports.env` is needed. Opening the UI is separate from starting checks, so building or testing never opens a visible browser.
