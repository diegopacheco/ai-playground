<p align="center">
  <img src="assets/seagotchi-logo.png" width="240" alt="Seagotchi pixel-art sea lion logo">
</p>

<h1 align="center">Seagotchi</h1>

A 16-bit style virtual pet built with Three.js and WebGL. Care for Blubber, a California sea lion resting on a rocky Pacific cove while waves roll and nearby sea lions swim past.

## Render

![Five-second Seagotchi gameplay render](assets/seagotchi.gif)

The five-second GIF records the running WebGL application. The ocean waves and nearby sea lions remain in motion while a fish is thrown directly into Blubber's open mouth. After eating, Blubber grows into the fat-fat stage and receives a pet with an animated reaction.

[Open the compact five-second MP4](assets/seagotchi-5s.mp4)

## Features

- Animated low-poly WebGL ocean and coastal scene
- Food, sleep, and happiness meters
- Fish feeding, sleeping, and petting actions
- Synthesized sea-lion barks, honks, and snores
- Six-note sea-lion song with a sound on/off control
- Persistent game days that advance every 60 seconds
- Fat-fat, super-fat, uber-fat, and chonkers growth stages
- Rival rock-climbing, pooping, and loud stinky burp events
- Chonkers achievement for dedicated feeding
- Cute smooth-shaded sea lion with big shiny eyes and rosy cheeks
- Sixteen head options shown as pixel icons of each hat (the name shows as a tooltip): no hat, golden crown, blue hat, viking hat, blonde wig, party hat, chef hat, spinning propeller cap, pirate hat, cowboy hat, rubber duck, Santa hat, top hat, wizard hat, flower crown and bunny ears
- Swimming burns it off: each swim takes away exactly the weight one fish adds, down to SLEEK
- Season picker behind the calendar button: Spring (flowers, a cherry blossom tree and falling petals), Summer (sunny cove), Fall (pumpkins and falling orange leaves) and Xmas (snow, a decorated tree with blinking lights, string lights on the rock and a Santa hat)
- The season centerpiece is placed where it never covers the sea lion or the HUD panels, on desktop and on phones
- Sea lion on a rock favicon
- Mouse and touch scene rotation
- Responsive handheld-console interface

## Requirements

- Node.js 20.19 or newer
- npm

## Production build

```bash
npm install
npm run build
```

The optimized files are written to `dist`.

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Installs dependencies and prepares the app |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-frontend.sh` | Builds the game with Vite into `dist` |
| `./scripts/start-all.sh` | Starts every service and prints the full link of each one |
| `./scripts/status.sh` | Shows every service port as UP or DOWN |
| `./scripts/test-all.sh` | Checks that the production build succeeds (the project has no automated tests) |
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
