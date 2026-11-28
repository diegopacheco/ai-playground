# Mochi Ronin

Mochi Ronin is a cute cartoon hack and slash game that runs in the browser. A tiny samurai defends Sakura Island from
waves of slimes, oni and tengu crows, levels up with every kill, and opens treasure chests to find better swords and
armor until the Oni King shows up.

Play it: https://diegopacheco.github.io/ai-playground/games/mochi-ronin/

It is built with plain HTML, CSS and JavaScript. three.js draws the 3D world and every model in the game is generated
by a Blender script.

![Title screen](printscreens/01-title.png)

## How it works

1. `tools/build_models.py` runs inside Blender and builds every model from simple shapes, then exports one GLB per model.
2. `js/assets.js` loads the GLB files, repaints them with toon shading and adds an ink outline to each mesh.
3. `js/world.js` builds the island, lights, falling petals and the colliders for trees, rocks and lanterns.
4. `js/main.js` runs the loop: it reads input, updates the hero, the enemies, chests, hearts and the camera.
5. `js/rules.js` holds every number of the game: xp curve, damage, armor, loot and wave contents. It has no rendering code.
6. A wave is cleared, a chest drops, the next wave starts after a short break. Wave 6 is the Oni King.
7. After the king is defeated the player can keep going with stronger waves or start a new adventure.

## Architecture

![Architecture](printscreens/architecture.png)

## Features

* **Three hit combo**: tap slash three times, the third hit jumps, reaches further and hits harder.
* **Spin slash**: hold slash and release to hit everything around the hero.
* **Dash**: a short burst that passes through attacks, used to leave the red danger circles.
* **Level up**: every kill gives xp. A new level raises max HP and power and heals the hero fully.
* **Treasure chests**: one drops after every wave and three are hidden on the island. A golden arrow points to the nearest one.
* **Swords**: Bamboo Stick, Iron Katana, Jade Katana, Flame Katana and Star Katana. Each one is a different Blender model with more attack and reach.
* **Armor**: Cloth Gi, Leather Do, Iron Do, Dragon Do and Star Do. Armor recolors the kimono and adds shoulder pads and a kabuto helmet.
* **Enemies**: hopping slimes, club swinging oni that telegraph their hit, tengu crows that keep distance and throw feathers.
* **Oni King boss**: jumps and slams a wide area, and calls slimes when below half health.
* **Juice**: hit stop, camera shake, sparks, floating damage numbers, critical hits, heart drops and sakura petals.
* **Sound**: effects and a small looping tune are synthesized with Web Audio, there are no audio files.
* **Touch controls**: a virtual stick with slash and dash buttons appears on touch devices, with a lighter render setup and layouts for portrait, landscape and small phones.

## Controls

| Action | Keyboard and mouse | Touch |
|---|---|---|
| Move | `W A S D` or arrow keys | Left stick |
| Slash | `Space`, `J` or left click | Slash button |
| Spin slash | Hold slash, then release | Hold the slash button, then release |
| Dash | `Shift` or `K` | Dash button |
| Open a chest | Walk into it or slash it | Same |
| Pause | `P` or `Esc` | Pause button |
| Sound on and off | `M` | Note button |

## Stack

* **HTML, CSS, JavaScript modules**: no framework, no bundler and no build step for the code.
* **three.js 0.187**: the only library, vendored in `vendor/` so the game works offline.
* **Blender 5.2**: generates the 23 GLB models from `tools/build_models.py`.
* **Web Audio API**: all sound effects and music.
* **node:test**: unit tests for the game rules, no test library.
* **python3 http.server**: serves the static files locally.

## Contracts

There is no backend and no HTTP API. The contract of the game is the public surface of `js/rules.js`:

| Function | What it does |
|---|---|
| `newPlayer()` | Returns the starting hero: level 1, 60 HP, Bamboo Stick and Cloth Gi |
| `xpToNext(level)` | Xp needed to leave a level, grows 35 percent per level |
| `gainXp(player, amount)` | Adds xp, applies every level gained and returns how many |
| `attackDamage(player, multiplier)` | Power plus sword attack, times the combo, spin or critical multiplier |
| `damageTaken(player, raw)` | Raw damage minus armor defense, never below 1 |
| `rollLoot(player, roll)` | Picks the chest content: the weakest gear slot gets the next tier |
| `applyLoot(player, loot)` | Equips the loot and returns the text for the banner |
| `enemyStats(kind, wave)` | Enemy stats scaled by the wave number |
| `waveSpec(wave)` | The list of enemies of a wave, the king every sixth wave |

## Key design decisions

* **Rules apart from rendering**: `rules.js` is pure, so leveling, loot and balance are tested in Node without a browser.
* **Models as code**: the Blender script is the source of the art. Changing a color or a shape is a one line change and a rebuild.
* **Named pivots**: each model exports empties such as `armR`, `legL`, `lid` and `grip`. The game animates those nodes with code, so no animation clips are needed.
* **Shared look in one place**: `assets.js` converts every Blender material to a three step toon material and adds the outline, so models stay consistent.
* **Chests never disappoint**: loot always upgrades the weakest slot. Once everything is maxed a chest gives a Giant Onigiri with more max HP.
* **Player state is one plain object**: `{ level, xp, hp, maxHp, power, sword, armor, kills }`. Sword and armor are indexes into the `SWORDS` and `ARMORS` tables.
* **Game state on `window.game`**: the running state is reachable from the browser console, which is how the screenshots below were automated.

## How to run

```bash
./scripts/setup.sh
./scripts/start-all.sh
./scripts/ui.sh
```

Run the tests:

```bash
./scripts/test-all.sh
```

Rebuild the models after editing `tools/build_models.py` (needs Blender, without it the committed models are kept):

```bash
./scripts/build-all.sh
```

## Printscreens

**Title screen**: the hero idles on the island while the camera orbits. The panel lists the controls.

![Title screen](printscreens/01-title.png)

**Wave start**: the HUD shows level, HP and xp on the left, wave and enemies left on the right, and the current sword and armor at the bottom. The golden arrow points to the nearest unopened chest.

![Wave start](printscreens/02-wave-start.png)

**Combat and level up**: a slash arc in the color of the Jade Katana, xp popping out of a defeated enemy and the level up banner with the new stats.

![Combat](printscreens/03-combat.png)

**Wave four**: the hero now wears the Dragon Do with the kabuto helmet and carries the Flame Katana. Slimes and an oni close in.

![Wave four](printscreens/04-wave-four.png)

**Late game level up**: fighting the Oni King with the Star Katana. The king health bar sits at the bottom.

![Level up](printscreens/05-level-up.png)

**Chest loot**: an opened chest with its light beam, and the banner naming the armor that was found.

![Chest loot](printscreens/06-chest-loot.png)

**Oni King**: the boss in the air above the red danger circle that marks where the slam will land.

![Oni King](printscreens/07-oni-king.png)

**Victory**: the summary after the king falls, with the choice to keep slashing or start over.

![Victory](printscreens/08-victory.png)

**Mobile portrait**: compact HUD at the top, touch stick on the left, dash and slash buttons on the right.

![Mobile portrait](printscreens/09-mobile.png)

**Mobile landscape**: the same controls on a phone held sideways.

![Mobile landscape](printscreens/10-mobile-landscape.png)

## Scripts

All scripts live in `scripts/` and run from any directory of the repository.

| Script | What it does |
|---|---|
| `./scripts/setup.sh` | Checks the tools and files the game needs and prepares the app |
| `./scripts/build-all.sh` | Builds every part of the app |
| `./scripts/build-frontend.sh` | Exports the models with Blender and syntax checks the JavaScript |
| `./scripts/start-all.sh` | Starts the static server and prints the full link |
| `./scripts/status.sh` | Shows every service port as UP or DOWN |
| `./scripts/test-all.sh` | Runs every test suite |
| `./scripts/unit-test.sh` | Runs the unit tests of the game rules |
| `./scripts/ui.sh` | Opens the game in the browser |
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
