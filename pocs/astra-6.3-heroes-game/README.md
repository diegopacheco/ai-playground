<img src="public/crown.svg" width="80" alt="Crownfall crown">

# Crownfall

[Play Crownfall](https://diegopacheco.github.io/ai-playground/games/crownfall/) · [Games catalog](https://diegopacheco.github.io/ai-playground/games/#puzzle)

Lead Sir Aldric across a valley of mines, river crossings and guarded roads. Capture the Black Keep by the end of day 14 in this single-player, DOS-style strategy game.

![The starting position on King’s Road, with Highcourt to the west and the Black Keep in the northeast](printscreens/desktop.png)

## Run and test

Use Node.js 22.12 or newer, npm, Bash, lsof and a WebGL 2 browser. Run these commands from the project folder.

```bash
./scripts/setup.sh
./scripts/build-all.sh
./scripts/start-all.sh
./scripts/test-all.sh
```

Open the link printed by the start script. For a phone, serve the contents of `dist/` from a static web host the phone can reach. Keep the assets alongside the HTML. The preview script listens only on the development computer.

The Node tests check routes, rewards, income, recruitment, victory, defeat and the time limit. Chromium tests play a campaign through victory, reload during combat, tap controls and check 12 viewport sizes. Set `GAME_URL` to a deployed game URL ending in a slash to run the same browser tests against that site. Run `CAPTURE=1 ./scripts/e2e-test.sh` to refresh the screenshots.

## How it works

1. Tap a destination to preview the road and its cost. Press Move or select the marked stop again.
2. Visit Highcourt to spend gold and materials on knights, archers and mages.
3. Secure the mine and windmill for daily income. Visit Star Tower for five mages.
4. Read the enemy’s next attack. Guard against heavy strikes or spend a crystal on Arc bolt.
5. End Turn restores 12 movement, heals up to 25 health and pays at least 250 gold.
6. Defeat the dragon at the Black Keep before time runs out. Losing all health ends the campaign.

## Features and controls

| Control | Action |
| --- | --- |
| Map | Drag to pan. Select a landmark, road, enemy or pickup to plan a trip. |
| Zoom and center | Use the plus, minus and focus buttons. The mouse wheel also zooms. |
| Minimap | Tap a spot to move the camera. The blue marker tracks Aldric. |
| Hero and troops | Inspect health, level, strength and each troop’s contribution. |
| Castle | Preview prices, plan a return trip and recruit at Highcourt. |
| Spells | Spend two crystals on Haste, Ward or Heal once each day. |
| Quest | Review the objective and plan a route to the keep. |
| Gear | Read the rules or start a new campaign after confirmation. |

## Architecture

![Hand-drawn diagram of input, campaign logic, rendering and local saves](art/architecture.png)

The browser sends pointer input to the campaign rules. Three.js draws a textured plane, sprites and the dotted route with an orthographic camera. HTML controls read the same state. The map can pan and zoom without moving the hero.

## Stack

- Three.js draws the world with nearest-neighbor sampling for crisp pixel art.
- JavaScript, HTML and CSS handle turns, touch input and responsive panels.
- Jersey 10 supplies the bundled pixel typeface. Web Audio generates feedback tones.
- Vite builds a static site with relative asset links.
- Node runs the rule tests. Playwright runs Chromium for interaction checks and screenshots.

## Contracts and data structures

The game uses no server API. `src/campaign.js` owns the rules, and `src/main.js` handles controls and saving.

| Contract | Behavior |
| --- | --- |
| `places` and `roads` | Each destination has map coordinates and a name. Optional sprite and health values identify pickups or encounters. Roads include bends for animation. |
| `route(game, target)` | Finds a lowest-cost road path, then stops at the first live guard or the last affordable point. |
| `arrive(game, step)` | Spends movement and resolves the final stop. Claimed rewards cannot be collected twice. |
| `fight(game, action)` | Attack, guard or bolt resolves one round. A defeated enemy cannot counterattack. |
| `crownfall.v1` | Local storage holds one campaign, including the current battle, inventory, troops, claimed sites, movement, health and day. |

Progress stays in the current browser for this site. Clearing site data removes the save. If storage is blocked, play lasts until the page reloads.

## Screenshots

The desktop view above shows the starting position. On a phone, the army and actions sit below the map in portrait mode. In landscape mode the panel moves to the right.

<img src="printscreens/phone.png" alt="Portrait touch layout" width="275">
<img src="printscreens/landscape.png" alt="Landscape touch layout" width="590">

The dotted route shows how far Aldric can travel before the Emerald Drake blocks the crossing.

![Route from Highcourt to the bridge](printscreens/route.png)

| Campaign | Army |
| --- | --- |
| ![Quest](printscreens/quest.png) | ![Hero](printscreens/hero.png) |
| Quest shows the deadline and plans a trip to the keep. | Aldric’s portrait opens his health, movement and army power. |
| ![Castle](printscreens/castle.png) | ![Mages](printscreens/army.png) |
| Highcourt shows the supplies needed for each recruit. | The mage panel explains how recruits improve Arc bolt. |
| ![Spells](printscreens/spells.png) | ![Battle](printscreens/battle.png) |
| Ward cuts damage in the next battle. | The drake has a heavy strike ready. Guard reduces its damage. |
| ![Menu](printscreens/menu.png) | ![Victory](printscreens/victory.png) |
| The game menu offers rules and a restart. | Capturing the keep ends the campaign and shows the winning day. |

## Scripts

All scripts resolve the project folder from their own location. The preview port is declared in `scripts/ports.env`.

| Script | Purpose |
| --- | --- |
| `./scripts/setup.sh` | Install locked dependencies and prepare Chromium. |
| `./scripts/build-all.sh` | Run the frontend build. |
| `./scripts/build-frontend.sh` | Bundle the static site into `dist/`. |
| `./scripts/start-all.sh` | Start the preview and print its link. |
| `./scripts/status.sh` | Show the preview port, state and process ID. |
| `./scripts/ui.sh` | Open the running preview with Playwright. |
| `./scripts/test-all.sh` | Run the rule and browser suites. |
| `./scripts/unit-test.sh` | Run the campaign rules in Node. |
| `./scripts/e2e-test.sh` | Test the built game in Chromium. |
| `./scripts/stop-all.sh` | Stop the preview started by this project. |
