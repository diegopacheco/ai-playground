# Night Block

A floating slice of city at night. Light from a corner shop reflects across the wet crossing. Below the pavement, the cut face reveals a tiled station, waiting commuters, and a silver train.

![The full city and subway cutaway in the offline viewer](printscreens/night-block.png)

The screenshot shows the whole block in a 1200 × 800 browser viewport. [Open the original 1536 × 1024 artwork](night-block.png).

## How it works

The artwork is a fixed-view render. Both levels share one perspective and lighting composition.
The build embeds the original PNG into a single HTML file.
The browser scales the scene to fit the available space while preserving its proportions.

## Architecture

![The build embeds the PNG artwork into the offline HTML viewer](architecture.svg)

## Stack

- PNG preserves the fine detail in the masonry, tracks, and reflected light.
- HTML and CSS display the artwork offline.
- Bash assembles the viewer. Python's standard library checks the embedded image.

## Contracts and design

The build reads `night-block.png` and produces `index.html`. The viewer contains one image with an accessible description. A single raster keeps both levels aligned at every viewport size.

## Run

With Node.js and npm installed, run `npx playwright install chromium` once. Then run `./scripts/start-all.sh` to open the diorama in its own Chromium window. The command stays attached to the terminal. Close the window or run `./scripts/stop-all.sh` from a second terminal.

You can also open `index.html` directly in any browser.

## Scripts

Run `./scripts/build-all.sh` to rebuild the viewer and `./scripts/test-all.sh` to verify that it contains the original image bytes and a text description.
