<img src="site/railfilms.svg" width="48" height="48" alt="Railfilms">

# Porto Alegre

A 16-second illustrated short follows a silver metro train past the Guaíba waterfront at sunset. The passing train, waterfront setting and rail sounds form an imagined scene inspired by Porto Alegre. The film and poster are included in the repository.

## Watch

Run the following from the project directory with Python 3, curl and lsof installed. Open the address printed by the script. Use the speaker control to hear the train.

```sh
./scripts/start-all.sh
```

## How it works

1. FFmpeg combines the illustrated waterfront, track and train, moving the train across the frame at 24 fps.
2. A synthesized rail rumble grows louder as the train approaches and fades as it recedes.
3. FFmpeg encodes VP9 video and mono Opus audio in one WebM and extracts a poster from the midpoint.
4. Python serves the HTML page, poster and finished film from the same directory.
5. The browser plays the film muted and loops it. Reduced-motion preferences open the page on the still poster.

## Architecture

![Artwork and rail sound pass through the encoder and local web server to the HTML player](artwork/architecture.svg)

## Features

- The native player supports seeking, pausing, sound and full screen.
- The WebM download contains the complete film and audio for offline viewing.

## Stack

- HTML, CSS and inline JavaScript provide the responsive player.
- Python's standard HTTP server serves only the public site directory on loopback.
- FFmpeg builds the 1280 × 720 WebM. The included encode is 1,297,290 bytes.
- Playwright runs the desktop and mobile-viewport checks in headless Chromium.

## Contracts and design decisions

| Request | Response |
| --- | --- |
| `GET /` | HTML player |
| `GET /media/porto-alegre.webm` | Complete VP9 and Opus film with the `video/webm` media type |
| `GET /media/poster.jpg` | Midpoint still shown before playback |

The build keeps the AI-generated city and train artwork in separate image layers. The moving layer uses transparency so the skyline stays fixed as the train passes. Both layers are included in [artwork](artwork/). All motion and audio are encoded ahead of time, so playback needs only the bundled media and a browser with WebM support.

## Player

![The train passes the waterfront in the Railfilms player](printscreens/player.png)

The train crosses in front of the Gasômetro chimney. The link above the film downloads the same WebM shown in the player.

## Run the tests

With Node.js 20 or later and FFmpeg installed, run the following from the project directory. Setup installs the pinned Playwright runner and its Chromium browser. The test script decodes the entire file, then checks playback progression, seeking through the loop boundary, downloading, mobile width and the reduced-motion setting.

```sh
./scripts/setup.sh
./scripts/start-all.sh
./scripts/test-all.sh
```

## Scripts

| Script | Purpose |
| --- | --- |
| `scripts/setup.sh` | Check prerequisites and install browser test tools. |
| `scripts/build-all.sh` | Rebuild the film and poster from the included artwork. |
| `scripts/build-frontend.sh` | Run the FFmpeg encoding and poster extraction. |
| `scripts/start-all.sh` | Start the local server. Pass `--wait` to keep a new server attached to the terminal. |
| `scripts/status.sh` | Check the server process and listening port. |
| `scripts/ui.sh` | Print the player address. |
| `scripts/test-all.sh` | Check the complete media file and run the browser tests. |
| `scripts/ui-test.sh` | Run only the browser tests against the running server. |
| `scripts/stop-all.sh` | Stop the project server. |

The server port is configured in `scripts/ports.env`.
