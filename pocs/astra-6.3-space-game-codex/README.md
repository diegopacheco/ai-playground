<img src="assets/astra.svg" alt="Astra" width="242">

Astra is a 2D spaceflight game. Launch from low Earth orbit, dodge asteroids, collect fuel and reach all eight planets. Fly toward the Sun to see how long the ship lasts.

![Earth at sunrise with Mars selected and a full tank](printscreens/launch.png)

## Play

Open [index.html](index.html) in a browser. Keep the assets folder beside it. The game works offline and needs no installation.

| Action | Keyboard | Mouse or touch |
| --- | --- | --- |
| Choose a course | A or D, left or right | Select a globe |
| Launch | Space | Launch |
| Steer | A or D, left or right | Drag across the sky or hold a direction |
| Boost | Hold Space or Up | Hold Boost |
| Pause or resume | P to pause, Esc to toggle | Pause, then Resume |
| Return to Earth | Open pause menu | Choose Return to Earth during a flight or away from Earth |

## How it works

The ship starts 408 km above Earth. Mars is the first target.<br>
Choose a globe to preview its route. A green dot marks the current planet.<br>
Once launched, the ship flies forward while you steer across the route.<br>
Each asteroid hit costs 24 percentage points of fuel. A cyan cell restores up to 24.<br>
Boost spends extra fuel. Reaching orbit refills the tank.<br>
An empty tank or solar impact ends the flight. Pick a new course from the last orbit or return to Earth.

## Features

* Every planet can be a departure point and a destination. Saturn has rings that pass behind and in front of its globe.
* The instruments track speed, fuel, time and distance from the nearer end of the route.
* The Sun triggers a heat warning, an expanding shockwave and flying debris.
* The game pauses when the window loses focus during flight. Sound and fullscreen have separate controls.

## Screenshots

Mars fills the view during approach. The destination row gives way to steering and boost controls.

![Mars approach with fuel and speed readings](printscreens/mars.png)

The Sun destroys the ship before it reaches the surface. A recovery menu follows the explosion.

![Solar impact with fragments and a shockwave](printscreens/solar.png)

On phones, the launch screen keeps every planet in reach. Tap the keyboard icon to see the controls.

<img src="printscreens/mobile.png" alt="Phone view with Earth below the ship and the full planet row" width="300">

## Architecture

![Hand-drawn flow from keyboard, mouse and touch through flight state to the canvas, instruments and audio](printscreens/architecture.png)

The browser runs the entire game in [index.html](index.html). Each animation frame reads input, updates the flight, checks for impacts and draws the scene. Opening a dialog suspends the simulation.

## Stack

* HTML and CSS provide the controls, dialogs and responsive layout.
* JavaScript and Canvas 2D draw the ship, planets, star field and effects without a game engine.
* Web Audio generates sound effects on demand.
* Node.js serves the static files for local browser tests.
* Playwright checks the game in headless Chromium.

## Contracts and APIs

The optional local server accepts requests for `/`, `/index.html` and the game's files under `/assets/`. Unknown paths return HTTP 404. No account, remote service, database or saved progress is involved.

## Data and design decisions

* Planet names, average orbital radii and textures share the same index. Route lengths use differences between orbital radii. Planet positions, speed, altitude and travel time are simplified for arcade play.
* The flight moves through ready, flight and lost states. A normalized progress value tracks each trip. Solar impact occurs at 91% of the route.
* Each asteroid or fuel cell records its lane, encounter point and whether it was hit. Each can affect the ship once.
* The shaded globes are stored locally so the game can draw them directly from disk.

## Run and test

Install Node.js with npm for the scripts. From the project directory, run the following commands.

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/status.sh
./scripts/test-all.sh
./scripts/stop-all.sh
```

Open the link printed at startup to play. The tests can also start a temporary server and stop it afterward. They fly the Earth to Mars route in real time, then use shorter controlled encounters to check other arrivals, solar impact, fuel, recovery and phone controls.

## Artwork

The ship and Earth sunrise are original generated images. The planet, Sun and Milky Way maps come from [Solar System Scope](https://www.solarsystemscope.com/textures/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The spherical views were projected, shaded and compressed for this game. The instruments use [Oxanium](assets/oxanium-license.txt). The diagram uses Caveat.

## Scripts

The scripts resolve the project directory from their own paths. The frontend setting in [scripts/ports.env](scripts/ports.env) uses zero to request an available local port.

| Script | Purpose |
| --- | --- |
| `./scripts/setup.sh` | Install Playwright and Chromium |
| `./scripts/build-all.sh` | Build the game |
| `./scripts/build-frontend.sh` | Copy the playable site to `.run/site/` |
| `./scripts/start-all.sh` | Start the local server and print its address |
| `./scripts/status.sh` | Report the server state, port and process ID |
| `./scripts/ui.sh` | Open the running site in headless Chromium and save `.run/ui.png` |
| `./scripts/test-all.sh` | Run all tests |
| `./scripts/e2e-test.sh` | Run the Playwright flight checks |
| `./scripts/stop-all.sh` | Stop the local server |
