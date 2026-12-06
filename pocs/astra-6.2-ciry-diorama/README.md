# Night Block

A floating slice of city at night. Light from a corner shop reflects across the wet crossing. Below the pavement, the cut face reveals a tiled station, waiting commuters, and a silver train.

![The full city and subway cutaway in the offline viewer](printscreens/night-block.png)

The screenshot shows the whole block in a 1200 × 800 browser viewport. [Open the original 1536 × 1024 artwork](night-block.png).

## How it works

The opening view displays the original PNG. Drag to orbit the textured 3D block. Shift-drag pans, and the scroll wheel zooms. On touch screens, drag with one finger or pinch with two. Select **Original view** to return to the photograph.

With the canvas focused, arrow keys orbit, Shift and arrows pan, plus and minus zoom, and Home resets the view.

![A rotated view of the street, platform, and train](printscreens/orbit.png)

The rotated view exposes the thickness of the block. Details such as windows, signs, and clothing are baked into the surface textures. Hidden façades, roofs, and station surfaces are approximations reconstructed from the single reference.

## Architecture

![The geometry and artwork feed the offline browser viewer](architecture.svg)

## Stack

- WebGL draws the triangle meshes with depth testing.
- JavaScript handles the camera, pointer input, and keyboard controls.
- HTML and CSS present the offline viewer and its camera controls.
- Bash embeds the artwork and scene code. Python checks the embedded PNG.

## Contracts and design

`scene/model.js` builds triangles with position, texture coordinates, and material data. `scene/camera.js` uploads the mesh and artwork to WebGL. The build packs both into `index.html`, which opens directly from disk.

## Run

With Node.js and npm installed, run `npx playwright install chromium` once. Then run `./scripts/start-all.sh` to open the diorama in its own Chromium window. The command stays attached to the terminal. Close the window or run `./scripts/stop-all.sh` from a second terminal.

You can also open `index.html` directly in any browser.

## Scripts

Run `./scripts/build-all.sh` to rebuild the viewer and `./scripts/test-all.sh` to verify that it contains the original image bytes and a text description.
