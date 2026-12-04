# Roadmap

Targetcam shows the live picture of an InfiRay P2 Pro thermal camera and a normal webcam in the browser, with three
film-inspired modes. See `README.md` for how to run it and how each part works.

## Done

- **Predator (thermal view):** live stream from the P2 Pro with min / max / centre markers, hover readout, pinned spots,
  colormaps (including the film's thermal palette), auto or manual range, mirror, rotate, offset, snapshot (PNG + CSV),
  °C / °F, pause, optional temperature readings, the film's targeting animation (with Retarget, aim at the hottest or
  coldest point) a strip of changing alien glyphs and optional signal glitches.
- **Robocop (targeting):** pick a webcam and lock onto a target. Four finding methods: *Colour* (learns the colour
  from a box you draw, finds it again if it leaves the picture), *Lock* (OpenCV tracker), *Auto* (show a pen and hold it still, no box and no model) and *AI* (find things by name:
  faces, eyes and heads with a fast built-in detector, a small list of everyday things with YOLOX). Film-style HUD, scanlines and
  interlacing, mirror, optional facial-expression readout (a toy), eased face rectangle and readout panel.
- **Terminator (continuous scan):** the picture is searched again and again; every result is drawn as a wireframe mesh from
  top to bottom over what was found (no visible scan line), with the screen text of the film; Stop freezes the marks.
- **Hands:** the word `hand` / `thumbs up` finds hands through the optional MediaPipe Hand Landmarker; the mesh wraps the
  finger silhouette.
- **Consent before downloads:** no model file is fetched until the user agrees in a window that names its size, source
  and destination.
- **One-command start:** `python run.py` makes the virtual environment and builds the web page (asking first), then the
  backend serves page and API together; Windows, macOS (webcam modes) and Linux.
- Backend: FastAPI + OpenCV, cameras opened only while their tab is
  open, WebSocket streams with JPEG frames, automated tests with synthetic frames and fake cameras.

## Ideas

- **Predator look:** the hatch pattern on hot areas, the glyph strip at the left edge, sound.
- **Pan / tilt tracker:** a small servo gimbal driven by an Arduino-class board over serial. The PC does the vision; the
  stream already reports the target's offset from the picture centre (`dx`, `dy`, -1 to 1) for this.
- **Virtual camera** for video calls (OBS Virtual Camera first, then a direct virtual camera from the backend).
- **Better pen finding:** a small custom-trained detector (training pictures labelled automatically by the colour
  method), or an open-vocabulary model that takes an example picture.
- **Better expression reading:** the current model is biased to neutral and weak on sad; alternatives are a different
  classifier or face-landmark based scores.
- Thermal and visible-light **fusion** (needs lens calibration), generated API types for the frontend.

## Known limits

- The P2 Pro (Predator) needs Windows or Linux: macOS converts its frames and drops the temperature rows. The backend
  cannot run in WSL (no USB camera streaming there). Mac and Linux are untested by the author.
- Temperatures are approximate (about ±2 °C) and have not been calibrated against a reference.
- Expression reading is a toy and not suitable for judging people.
- Out of scope for now: video recording, authentication, deployment beyond localhost.
