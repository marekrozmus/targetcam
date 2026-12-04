# Targetcam

Live thermal viewer for the InfiRay P2 Pro (USB, UVC camera) with a Python backend and a Next.js frontend.
Three modes: **Predator** (the P2 Pro thermal view), **Robocop** (a normal webcam, lock onto a pen or a face) and
**Terminator** (scan the webcam picture continuously and wrap a wireframe mesh around everything found).
See `ROADMAP.md` for what is done and what is planned.

> **Unofficial fan project.** Targetcam is not affiliated with, authorised or endorsed by the makers or rights holders of
> the films *Predator*, *RoboCop* or *The Terminator*. The names are used only to say which film each look is inspired
> by; they and any related marks belong to their owners. The visuals are drawn from scratch for this project, and no
> film footage, stills, sound or artwork is included.

<p align="center">
  <a href="docs/images/thermal-view.jpg"><img src="docs/images/thermal-view.jpg" width="32%" alt="Thermal view of a face with the target lock, glyph strip and controls"></a>
  <a href="docs/images/pen-tracking.jpg"><img src="docs/images/pen-tracking.jpg" width="32%" alt="A pen followed by the Robocop-style green outline and targeting readout"></a>
  <a href="docs/images/object-scan.jpg"><img src="docs/images/object-scan.jpg" width="32%" alt="A hand wrapped in a wireframe mesh with the Terminator-style red screen text"></a>
</p>
<p align="center"><sub>Thermal view with target lock · pen tracking · continuous wireframe scan (click an image to enlarge)</sub></p>

## Quick start

You need **Python 3.10+** and, once, **Node.js 20.9+** (only to build the web page; `.nvmrc` pins Node 24, the LTS the author tests with). Windows, macOS and Linux:

```
git clone <this repo>
cd targetcam
python run.py          # on macOS/Linux: python3 run.py
```

`run.py` checks what is missing and **asks before installing anything**: a `.venv` with the backend packages (numpy,
opencv-python, fastapi, uvicorn, from PyPI) and the web page (built once with pnpm into `apps/web/out`). Then it
starts the backend, which serves the page and the API on one address, and opens http://localhost:8000. Ctrl+C stops it.
Options: `--port N`, `--host ADDR`, `--no-browser`, `--yes` (answer yes to the questions), `--rebuild-web`. AI models
are separate: the app asks before downloading each one (see "Models and credits").

| | Predator (P2 Pro) | Robocop, Terminator (webcam) |
|---|---|---|
| Windows | yes (Media Foundation) | yes (DirectShow) |
| Linux | should work (V4L2), untested | yes |
| macOS | **no**: AVFoundation converts the picture and drops the temperature rows | yes (the browser or terminal needs camera permission) |

The Windows and Linux paths other than the author's own Windows machine are untested; please report what you find.

## How it runs

```
P2 Pro / webcam --USB--> your computer
                  |
   Python backend (FastAPI + OpenCV, port 8000) also serves the built web page
                  | WebSocket /ws/stream and /ws/robocop (JSON + JPEG per frame), REST /api/*
   Browser: http://localhost:8000
```

The P2 Pro delivers a 256x384 YUY2 frame: the top 192 rows are the image, the bottom 192 rows hold 16-bit raw
temperatures (`°C = raw / 64 - 273.15`, approximate, camera accuracy is about +-2 °C). It is read with
`CAP_PROP_CONVERT_RGB=0` through Media Foundation (Windows) or V4L2 (Linux); DirectShow would lose the temperature
rows. The camera is found by its frame size, not by index.

**WSL:** the camera does not stream into WSL2 (isochronous USB transfers fail over USB/IP). Run the backend on
Windows itself; do not attach the camera to WSL (`usbipd detach --busid <BUSID>` gives it back).

## Development

Backend and web page separately, with live reload for the page (needs `pnpm install` once):

```
cd apps/backend && ../../.venv/bin/python -m uvicorn app.main:app --port 8000    # Windows: ..\..\.venv\Scripts\python.exe
pnpm dev:web          # http://localhost:3000 talks to the backend on port 8000
```

Backend API docs: http://localhost:8000/docs. A quick camera check without the web app:
`python -m app.prototype --live` in `apps/backend` (press `q` to quit). `TARGETCAM_PYTHON=<python>` makes `run.py` use
that interpreter as it is.

## Look

(The `reference/` folder, film stills used while designing the look, is not part of the repository.)

A dark HUD theme: scanlines over the page, corner brackets and a LIVE readout on the video, chamfered panels with
glowing edges, a status bar in both modes. The accent colour follows the mode: green for Robocop, amber for Predator
(`apps/web/app/theme.css`, loaded after `globals.css`). The header clock and the frame readout are small client
components (`Clock.tsx`, `ViewHud.tsx`).

## Features

<p align="center"><a href="docs/images/thermal-view.jpg"><img src="docs/images/thermal-view.jpg" width="70%" alt="Thermal view of a face with the target lock, glyph strip and controls"></a></p>


- Live thermal image (pixelated upscale) with min, max and center markers. The default colormap, **predator**, is the
  film's thermal palette: hard-edged bands from black through navy, blue, cyan, green, yellow, orange and red to a pale
  hot core (the order and hues were measured from the film clip, the brightness is set for a screen); the usual
  inferno, jet, hot, bone, turbo and plasma are still in the dropdown.
- Hover for the temperature under the pointer, click to pin up to 8 spots. **Show temperatures** (top of the panel) switches
  off every reading (the min / max / centre markers, the hover readout, pinned spots and the range in the status bar), as
  the film shows none.
- **Targeting**, the Predator's "laser triangulation", modelled on a film clip: when something is clearly hotter than its
  surroundings (the hottest point at least 5.5 °C above the coldest; kept until the spread falls below 4 °C, so it does not
  flicker) a solid red slab grows up from the bottom edge and narrows into the base bar of a triangle, two slanted slabs sweep in
  from the top corners and settle around it (the three bars never touch each other, as in the film), and the huge
  triangle contracts over the hottest point while its bars thin out, turns into a thin pale-cyan outline and blinks (the lock);
  then three translucent red beams run in from the bottom-left corner and end in three small pink dots on the target. The
  readout in the picture says `searching` or `target locked`. **Retarget** (next to the switch) plays the whole sequence
  again, so you can watch it more than once; on a quiet scene it aims at the hottest point as it is and the beams go away
  by themselves after a moment. **Aim at** chooses the hottest or the coldest point (a thermal camera sees heat, not objects, so it cannot target a named thing like a pen). Along the bottom edge runs a strip of
  made-up alien glyphs that keep changing (**Alien glyphs** switches it off). **Signal glitches** (off by default) makes the picture tear for a moment every few
  seconds, like an unstable video feed: shifted bands, thin interference lines and a short drop-out. The choices are
  remembered by the browser.
- Controls (Predator): **Mirror image** sits at the top of the panel next to Pause and Snapshot and is remembered by the
  browser (the thermal picture is flipped in the backend, so the markers and the pixel readout match it); pause, snapshot (PNG + CSV, saved by the backend in `output/snapshots`), °C/°F, colormap,
  auto/manual range, mirror, rotate, temperature offset.
- Robocop mode: choose a webcam, drag a box around a pen, tracker follows it with a HUD.
- Status bar with stream state, camera state, resolution, fps and color range.
- The thermal camera is only open while the Predator tab is connected (released about 5 s after you leave it or close
  the page), so Robocop mode never competes with it for the USB bus or CPU. Robocop's webcam is likewise only open in
  Robocop mode.
- Auto-reconnect when the backend drops; the backend retries every 2 s when the camera is missing or unplugged.

## Robocop mode (visible-light camera, lock onto a pen)

<p align="center"><a href="docs/images/pen-tracking.jpg"><img src="docs/images/pen-tracking.jpg" width="70%" alt="A pen followed by the Robocop-style green outline and targeting readout"></a></p>


Switch to the **Robocop** tab. Pick a camera in the side panel (the thermal camera is never offered, and only
the active mode keeps its camera open). Then **drag a box around the pen**. A tracker follows only that box and the
HUD shows `TARGET LOCKED` with the box and its offset from the image centre (`-1..1`, handy for the pan/tilt
tracker later). `Unlock` clears the target; `TARGET LOST` appears when the tracker loses it, then drag a new box.

**Read emotions** (Target section): looks for a face and shows its facial expression next to it, with the likelihood
of eight expressions (neutral, happy, surprised, sad, angry, disgusted, scared, smirking) as little bars, plus an
optional joke "HR verdict" for the label (a toy for a demo: "Candidate just heard the salary range."). It switches
to the AI method looking for `face`, finds the face with YuNet and reads it with Microsoft's FER+ model through
OpenCV (35 MB, downloaded once into the models folder, no PyTorch, about 5 ms per frame). The label is a running
average over a few frames, so it does not flicker. The model says neutral or happy for almost everything, so there are two controls to bring out the rest:
**Calibrate resting face** (look at the camera with a relaxed face for 2 s; afterwards the scores say how far you are from
your own resting face, whatever the model's bias, the lighting or glasses) and **Sensitivity** (without calibration it
divides the neutral score, so other expressions win more easily). **Show raw model output** displays what the model
itself said. Be realistic about it: a smile is easy to read, but sad and angry
are often just a neutral face, accuracy on a webcam is lower than on the model's test set, and an expression is not
what a person feels. It is not suitable for judging real people (in the EU, emotion recognition in hiring is
restricted by the AI Act). Entertainment only.

The **Film look** checkbox (on by default) makes the picture look like an old video monitor, as in the film: scanlines,
real interlacing (each frame only refreshes every other row, so fast movement leaves comb-like streaks), muted
colours, soft focus and darker corners.

The **Mirror image** checkbox flips the picture left-right like a mirror (so moving left moves the image left). It is
applied before tracking, so the HUD and the reported offsets use the same mirrored view. It is on by default, and your
choice is remembered in the browser.

Finding methods are pluggable (`METHODS` in `apps/backend/app/robocop.py`) and chosen in the Method dropdown:

- **Colour** (default): learns the dominant colour inside the box you drew (the box can be mostly background) and
  follows the best blob of that colour in every frame. If the pen leaves the picture, it shows `TARGET LOST ·
  searching…` and locks on again when the colour comes back. Best for a clearly coloured pen. It can be fooled by
  other things of the same colour, and it needs a saturated colour (a white or grey pen gives "no distinctive colour").
- **Lock**: an OpenCV tracker follows the box. Works on any pen but drifts easily and cannot recover once lost.
- **Auto** (`apps/backend/app/autopick.py`): show a pen or pencil to the camera and hold it still for about half a
  second; no box and no model download. The picture is compared with the background it has seen (so keep the camera
  and the lighting steady), the foreground is thinned to its narrow parts (a hand is wide and drops out, a pen stays)
  and a long, straight, thin piece that stays in place is locked. From then on the Colour follower tracks it, or an
  OpenCV tracker for a black or white pen. If it loses the pen it searches again; **Unlock** restarts the search. It is
  a heuristic, not recognition: a busy or changing background, a pen pointing at the camera or another long thin
  object can fool it, and then Colour or Lock with a drawn box is the fallback.
- **AI detector**: finds the target **by name, with no box**, from a small fixed list. Type a word (or several, comma
  separated: `face, cup`) and press Look. The panel lists everything it can find. Two models are used, depending on the
  word, and each is downloaded once the first time a word needs it:

  - `face`, `eye` (both eyes), `head`: OpenCV's **YuNet** face detector. Fast (about 10 ms), accurate, no PyTorch. It is
    also run on shrunken copies of the picture, so a face that fills the frame (close to a webcam) is found too. A
    230 KB model file.
  - `person`, `cup`, `bottle`, `phone`, `laptop`, `keyboard`, `mouse`, `remote`, `tv`, `book`, `clock`, `scissors`,
    `chair`, `backpack`, `banana`, `apple` (and a few synonyms such as `mug` or `monitor`): **YOLOX-S** from the
    OpenCV Zoo, a 35 MB ONNX file run through OpenCV (`apps/backend/app/objects.py`), no PyTorch. It knows the 80 COCO
    object classes and Targetcam offers this selection of them. Edit `OBJECT_CLASSES` to offer others.
  - `hand` (also `hands`, `palm`, `thumb`, `thumbs up`): Google's **MediaPipe Hand Landmarker**
    (`apps/backend/app/hands.py`, about 20 ms): finds up to two hands and their 21 finger joints, which are turned into
    a first silhouette that GrabCut then pulls onto the real skin edge (about 35 ms), so a thumb held up is outlined as a thumb (and in Terminator mode wrapped by the mesh, whose outline is drawn as a smooth Bezier curve through the points; objects with straight edges such as a phone keep their straight sides). It
    needs the **optional** `mediapipe` Python package (large, about 100 MB with its helpers): `python run.py --hands`, or
    `pip install mediapipe` in the venv. Without it the word `hand` shows a note and everything else still works. The
    8 MB model file is downloaded after you agree, like the others.
  - **A pen is not in the list** (it is too thin for a general detector). Use the **Auto** method for that. Any other
    word just shows a note saying it is not in the list.

  The detector runs in a background thread, so the video never waits for it; between detections the colour follower keeps the green outline smooth.

  The panel shows what the model scored in its latest run, **even when it is below the cut-off** (for example
  `Best match: "cup" scores 0.22 (below the cut-off 0.35)`), so you can see whether a word is understood at all. Use the
  **Cut-off score** slider to accept weaker matches (lower finds more, with more false hits). Once a target is
  found, matches close to where it was are accepted down to 60% of the cut-off, and the lock is kept for a few
  seconds, so a score flickering around the cut-off does not drop it. The default cut-off can be set with the
  environment variable `TARGETCAM_AI_CONF` (default 0.35).

  **Where models are stored:** `~/.targetcam/models` (on Windows `C:\Users\<you>\.targetcam\models`, change it with
  `TARGETCAM_MODELS`). They are downloaded once and kept there, outside the project, so syncing the project does not
  delete them. The backend prints `[targetcam] AI models folder ...` listing what it finds there.

  **Face parts are never followed by colour:** the colour follower is only for objects such as a pen. For `face`,
  `eye` and `head` the detector's own box is used, and for other objects the follower's box must stay about the size of
  the detection and near it, otherwise (it has locked onto a big blob of the same colour, such as clothing) it is
  ignored.

  **No flip-flopping:** a detection that is not where the target is has to win 3 detector runs in a row before it
  replaces the target, so an occasional false detection (a "face" on a torso) does not make the target jump away and
  back. Faces whose shape is implausible (eyes not level, nose above the eyes, wrong proportions) are dropped, and of
  two eyes with the same score the one nearest to the current target stays.

  **Holding a pen in front of a face:** when the detector finds the pen, the colour follower learns its colour from the
  detection box, but only colours that are (nearly) exclusive to that box. Skin is all around the box, so it is
  ignored and only the pen's colour is followed. The follower keeps the lock for up to 10 s while it still sees the
  colour, even if the detector's score dips. A detection that is far from the pen or of a very different size must
  score clearly higher (2.5 times the cut-off, at least 0.25) to take over.

  To check the detector on its own, without the web app:

  ```powershell
  cd apps\backend
  ..\..\.venv\Scripts\python.exe -m app.ai_check --camera 0 --prompt "face, cup"
  ```

  `app.ai_check` loads the models (the first run downloads them), prints the time per detection and the detections found,
  and saves `output\ai_check.png` with the boxes drawn (`--image photo.jpg` uses a picture instead of the camera).

Tracker quality of the Lock method: OpenCV 5.1 only ships the basic **MIL** tracker without extra files. The status panel shows which
tracker is active. For better tracking of a thin pen, either put the `vittrack.onnx` model from the OpenCV Zoo
into `apps/backend/models/` (used automatically, tracker `vit`), or use a build that has CSRT
(`opencv-contrib-python`, which replaces `opencv-python` in the venv; used automatically, tracker `csrt`).

## Terminator mode (continuous scan, the mesh is redrawn every pass)

<p align="center"><a href="docs/images/object-scan.jpg"><img src="docs/images/object-scan.jpg" width="70%" alt="A hand wrapped in a wireframe mesh with the Terminator-style red screen text"></a></p>


A tab with the T-800's red vision, modelled on two film frames (not included in the repository). Pick a camera, type what
to look for (default `face`) and press **Scan**.

**How it works.** The scan **repeats until you press Stop**: the picture is searched, the result is drawn, and the next
search starts at once. Each result is drawn as a **wireframe mesh over everything found**, from the top of the picture to
the bottom in about 0.7 s, with a small `01 FACE 94` tag (label and score). The previous marks disappear row by row as
the new ones appear, so the mesh jumps to where the object is now. Nothing is tracked between scans: a mesh stays where it
was found until the next pass redraws it, so a fast-moving object is marked a moment late (how late depends on how long a
scan takes on your machine). **Stop** freezes the marks, **Clear** removes them and all the screen text (nothing is shown
before the first scan). You can change the words while it runs; they are read at the start of every scan. A scan error
(for example a model that is not downloaded yet) stops the loop and is shown in red under the Scan button. The marks are
dropped when you change the camera or the mirror setting, since they belong to one picture.

**What it looks for.** Words, comma separated, can be combined (`face, cup`):
- `face`, `eye`, `head`: the fast YuNet detector.
- `hand` (also `thumbs up`, `palm`): the MediaPipe hand model. It is an optional package, see the AI detector section.
- `cup`, `phone`, `person`, ...: the short list of everyday things, found by YOLOX (see the AI detector section).

**The mesh.**
- **It follows the object's real boundary**, not its rectangle. For each found item (faces get a globe instead) the scan
  cuts the object out of its detection box (`apps/backend/app/segment.py`): first by the colour that sets it apart from
  its surroundings (the same learning as the Colour method, so a pen in front of a face is cut out alone), and if it
  has no colour of its own with OpenCV's GrabCut. The outline comes back as `outline: [[x, y], ...]` in the scan result
  and the mesh is drawn only inside it, with rows and columns bowed a little so the shape looks wrapped. If the cut-out
  fails (a plain object on a plain background) the item keeps the rectangle mesh. Only the 3 best items are cut out
  (GrabCut costs about 0.1 s each).
- **Hands** bring their own outline: the 21 finger joints give a first silhouette that GrabCut pulls onto the real skin
  edge, and the outline is drawn as a smooth Bezier curve (objects with straight edges, such as a phone, keep their
  straight sides).
- **It gets denser as the object gets bigger**: about one line per 15 pixels (9 to 28 rows, 7 to 22 columns), so a
  large object is not covered by a few widely spaced lines. The setting is `MESH_CELL_PX` in `apps/web/lib/terminator.ts`.

**The look** was measured from the frames, not guessed: the picture is a red duotone (shadows black, mid tones a deep red
such as 150/30/23, brighter areas salmon, only lamps nearly white; the mapping is an SVG filter built from the measured
colour stops in `apps/web/lib/terminator.ts`), the screen text is pale mint-white (about 221/239/228, wide bold capitals
with a soft dark edge), the meshes pale yellow-green and the mini-map grid pale cyan.

**The screen info** follows the frames: `CRITERIA:` with a row of asterisks and a count with a short label (`003 FACE`,
`HGHT 081`; labels are cut to four letters, as in the film, so `phone` is `PHON`), `DEGREE ABSOLUTE / CHECKSUM /
EXTRAPOLATION LEVEL`, a lattice mini-map with a blip per item, `SCAN MODE / ACQUIRE / PRIORITY` with one row per item
(`FACE 00287 00115 94` = x, y, score), `ALL MEASURED`, and two number pairs beside the best item. The numbers are real
values from the scan in the film's number format; until the first result arrives they are random digits. The text is
typed out once, then its numbers update in place on every pass. If the best item is on the right half of the picture the
text layout flips to the left, so it stays off the item.

**Technically:** `POST /api/robocop/scan {words, min_score?}` runs the detector once on the newest picture (as displayed,
mirror applied) and returns `{width, height, ts, words, note, items: [{label, score, x, y, w, h, outline}]}`, best first,
duplicates merged, at most 12 items, weak hits (score below 0.35) left out. The web page calls it again and again
(`apps/web/lib/useScanLoop.ts`; `DRAW_MS` is the drawing time of a pass). The camera and mirror setting are shared with
Robocop mode.

## Backend API

| Endpoint | Purpose |
|---|---|
| `GET /api/status` | camera state, index, fps, frame size |
| `GET/POST /api/config` | colormap, range, offset, mirror, rotate (send the full object) |
| `GET /api/temp?x=&y=` | temperature at one pixel |
| `GET /api/temps` | all temperatures, float32 little-endian (headers `X-Width`, `X-Height`, `X-Seq`) |
| `GET /api/frame.jpg` | latest rendered frame |
| `POST /api/snapshot` | save PNG + CSV |
| `WS /ws/stream` | per frame: JSON text (min/max/center, positions, range, fps), then binary JPEG |

Terminator: `POST /api/robocop/scan` (see above). Robocop endpoints: `GET /api/robocop/cameras` (probes camera indices, takes a few seconds),
`POST /api/robocop/camera {index}`, `POST /api/robocop/stop`, `GET /api/robocop/status`,
`POST /api/robocop/target {x,y,w,h}` (normalized 0..1) / `DELETE /api/robocop/target`,
`POST /api/robocop/method {method}`, `GET /api/robocop/frame.jpg`, `WS /ws/robocop` (same JSON + JPEG protocol).

CORS allows `http://localhost:3000`. The frontend reads the backend URL from `NEXT_PUBLIC_API_URL`
(default `http://localhost:8000`, see `apps/web/.env.example`).

## Tests

```powershell
cd apps\backend; ..\..\.venv\Scripts\python.exe -m pip install pytest httpx; ..\..\.venv\Scripts\python.exe -m pytest
```
```bash
pnpm --filter @targetcam/web test    # Node's built-in test runner, no extra dependencies
pnpm --filter @targetcam/web lint    # tsc --noEmit
```

Backend tests use synthetic frames and a fake camera, so they need no hardware.

## Layout

```
apps/backend/   FastAPI + OpenCV (app/camera.py, thermal.py, capture.py, robocop.py, main.py, prototype.py)
apps/web/       Next.js (App Router, TypeScript, plain CSS), built as a static site into apps/web/out
run.py          one-command start
scripts/        capture_test.py (Phase 0 camera scan), list_cameras.py
```

## Troubleshooting

- **Status bar says "camera disconnected"**: replug the camera; make sure nothing else (the Camera app,
  another browser tab, usbipd) holds it.
- **Wrong camera or none found**: run `python scripts\capture_test.py` to scan indices, or start the prototype
  with `--index N`.
- **Web app shows "Backend unreachable"**: the backend is not running, or `NEXT_PUBLIC_API_URL`
  points elsewhere (only needed for the dev server on port 3000, which uses port 8000 by default).
- **`/docs` shows `Not Found`**: the path is `/docs`, not `/api/docs`.
- **Temperatures look off**: use the offset control; the raw-to-°C formula is approximate and has not been
  calibrated against a reference yet.

## Models and credits

The AI features use three model files (they are not part of this repository). **Nothing is downloaded without your OK**:
the first time a feature needs one, the web app opens a window that says what it is for, how big it is, where it comes
from and where it will be saved (`~/.targetcam/models`), with **Download** and **Not now**. A declined model stays out
of the way, with a small *Review…* notice at the bottom of the screen. For unattended use, set
`TARGETCAM_ALLOW_DOWNLOADS=1` to agree to everything in advance (API: `GET /api/models`, `POST /api/models/<key>/download`
and `.../decline`). You can also download the files yourself and put them in the models folder (the file names are in the
list at `/api/models`). Each comes under its own licence, which you should read before reusing or redistributing them:

- **YuNet**, the face detector, from OpenCV Zoo (MIT licence as far as I know).
- **FER+**, Microsoft's facial-expression model, from the ONNX Model Zoo (MIT licence as far as I know).
- **YOLOX-S**, the object detector, from OpenCV Zoo (Apache-2.0 licence as far as I know).
- **MediaPipe Hand Landmarker** (optional, for hands), from Google (Apache-2.0 licence as far as I know); the `mediapipe` package is separate and optional.

Emotion readings are for entertainment only and are not a reliable measure of anyone's feelings.
