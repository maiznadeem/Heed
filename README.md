# Heed

A driver-attention detector: live video in, what the driver is doing out. (Working name of the folder: DistractedDriver.)

Takes a live camera or a video file of a driver, runs an ONNX image classifier on every frame, and shows what the
driver is doing (10 classes) with the model's own confidence. Every number, label, bar, timeline segment and log
row on the page is computed from the model's output for the frame on screen. Nothing is simulated.

## Setup (Windows, PowerShell)

```powershell
$env:UV_CACHE_DIR = "G:/Code/DistractedDriver/.uv-cache"   # keep uv's cache inside the repo
uv venv --python 3.14 .venv
uv pip install --python .venv/Scripts/python.exe fastapi "uvicorn[standard]" onnxruntime opencv-python-headless numpy pillow
uv pip install --python .venv/Scripts/python.exe pytest onnx httpx     # dev: tests and the stand-in model
```

## Models (not in this repo)

A model is a pair in `models/`: `<name>.onnx` + `<name>.json`. The JSON:

```json
{"model": "efficientnet_b0", "file": "driver_b0.onnx", "input_name": "frames", "output_name": "logits",
 "input": "float32 NCHW RGB 0..255, frame squashed to size x size (bilinear)", "size": 224,
 "classes": ["c0", "...", "c9"], "labels": ["Safe driving", "...", "Talking to passenger"],
 "temperature": 1.0, "held_out_driver_accuracy": null}
```

- Preprocessing: crop the frame to 4:3 (full height, width = height x 4/3), BGR to RGB, squash (no letterbox) to
  size x size with bilinear, float32 NCHW, values 0..255. Normalisation is inside the ONNX graph. The model was trained
  on 4:3 photos squashed to a square, so a 16:9 frame is cropped to 4:3 first; frames already 4:3 or narrower are not
  cropped. `--crop-x 0..1` places the crop (0 left edge, 0.5 centre, the default, 1 right edge); `--crop none` squashes
  the full frame (the round-1 behaviour). The crop (mode, crop_x, pixel rectangle) is in `session.json` and in `hello`;
  the page dims the video outside it by about 12% with a faint hairline at its edges, so a viewer sees what the model sees.
- Output: logits. Probability = softmax(logits / temperature).
- `models/` is gitignored. The trained models come from a separate training run.
- Until they exist: `.venv/Scripts/python.exe tools/make_standin_model.py` writes `models/standin_random.onnx` + `.json`,
  a tiny seeded random net with the same contract (`"standin": true`). The page then shows "Stand-in model, random weights".

## Run

```powershell
# camera 0 (the raw camera video is saved to the session folder as camera.mp4)
.venv/Scripts/python.exe -m ddd --source 0 --model models/standin_random

# a video file, played at its own frame rate, looping
.venv/Scripts/python.exe -m ddd --source path/to/clip.mp4 --model models/standin_random --loop

# options: --port 4873 (falls back to a free port above 4800)  --out DIR  --no-browser  --crop 4:3|none  --crop-x 0..1
```

The server answers only to `Host: 127.0.0.1:<port>` or `localhost:<port>` (anything else gets HTTP 400: DNS rebinding),
and accepts a WebSocket only from the page itself, `Origin: http://127.0.0.1:<port>` or `http://localhost:<port>`
(anything else, including no Origin, is closed with 1008 before accept: cross-site WebSocket hijacking).

The page is at `http://127.0.0.1:4873/` (opened automatically unless `--no-browser`). Keys: Space pauses/resumes
the pipeline, F toggles fullscreen. Ctrl+C stops the camera, files and server and finalises the session.

Batch (no server, no real-time pacing, every frame; timestamps = frame index / source fps):

```powershell
.venv/Scripts/python.exe -m ddd.batch --source path/to/clip.mp4 --model models/standin_random --out DIR
```

## Film renderer

```powershell
.venv/Scripts/python.exe -m ddd.render --session <session dir> --out film.mp4 [--fps 60] [--start S] [--end S] [--scale 1|2]
```

Replays a session through the same page (`index.html?render`) in headless system Chrome over the DevTools protocol
and pipes lossless PNG screenshots to one ffmpeg (libx264, crf 13, preset medium, yuv420p, bt709 tags, `-threads 6`).
Output is 1920x1080 (`--scale 2`: 3840x2160) at exactly `--fps`, plus `film.mp4.frames.jsonl`, one line per output
frame: `{n, t_out, t_session, session_i, src_frame, t_frame, shown, shown_conf, num_on_page, name_on_page}`. No model
runs: the picture is decoded from the session's source (or `camera.mp4`) at the recorded `src_frame`, the numbers come
from `frames.jsonl`. `--start/--end` are session times in seconds.

Time is virtual. Output frame n shows session time `start + n/fps`; the page is handed that time, runs the timers due by
then (every timer in `app.js` goes through one `clock`: real `setTimeout`/`requestAnimationFrame` live, a virtual
queue in render mode), applies the session frames whose `t` has passed, then pauses every CSS transition and animation
(`document.getAnimations()`) and sets its `currentTime` to the virtual time elapsed since it began. Only then is the
screenshot taken. Nothing depends on wall time, so rendering twice gives identical frames and a slow machine only takes
longer. About 15 s of render per second of film here (Chrome's software paint of the glass blur and the PNG encode
dominate). In render mode the page shows no cursor and no connection state; the stand-in note still shows.

The picture in a render is JPEG q95 at up to 1920 x scale wide (live: q85, up to 1920 wide), the same frame and the
same crop overlay.

## Measuring on labelled footage

```powershell
.venv/Scripts/python.exe -m ddd.measure --labels footage/sources.json --sessions <dir of session folders> --out DIR
```

Labels have the shape of `footage/sources.json` (per clip: `file`, `segments [{start_s, end_s, class: "c0".."c9"}]`;
other classes such as `"none"` are not scored). A session belongs to the clip whose file name is its source (newest
session wins); a frame is in a segment when `src_frame / fps` is in `[start_s, end_s)`. Writes `measure.json` and
`measure.md`: per class footage seconds, clips, frames, raw top-1 and shown-state (smoothed, held) recall and precision,
shown "Not sure" counted separately, and 10x10 confusion matrices (shown with a "Not sure" column, and raw). Classes with
no footage say "no footage", never 0. With a stand-in model the report says the numbers are meaningless.

## Sessions

Each run writes `<out>/<YYYYMMDD-HHMMSS>-<source>/` (default `--out`:
`G:/Claude/workspace/distracted-driver/scratch/detector/sessions`):

- `session.json`: model JSON + sha256 of the onnx, source, smoothing config, app commit, start/end, onnxruntime
  version/providers/threads, frames processed and any frames skipped because inference could not keep up.
- `frames.jsonl`: one line per processed frame, the same state the page receives:
  `{i, t, src_frame, probs_raw[10], probs[10], top, shown, shown_conf, since_t, fps, infer_ms, event}`.
- `events.json`: every change of the shown state `{t, class, conf}`; class -1 is "Not sure".
- Pauses (Space) are listed in `session.json` `pauses` with the frame count at that moment. A file source resumes at
  the next frame and its `t` continues without a gap; a camera records nothing while paused and its `t` (wall time) jumps.
- `camera.mp4`: camera sources only.

## Smoothing (`ddd/smoothing.py`, settings in `ddd/config.py`)

- EMA over probabilities, `alpha = 1 - exp(-dt / tau)`, `tau = 0.6 s`.
- The shown class changes only after another class has been the top smoothed class for `min_hold = 0.5 s`.
- If the top smoothed probability stays under `unsure_below = 0.40` for `min_hold`, the state is "Not sure".

## Tools and tests

- `tools/make_stills_clip.py`: the plumbing-test clip from ten generated stills (not an accuracy test).
- `.venv/Scripts/python.exe -m pytest -q`: smoothing, preprocessing and the crop, the session record, the Host/Origin
  checks, the render schedule and the measurement counting.

ONNX Runtime runs on the CPU provider with 4 intra-op threads and 1 inter-op thread (`ddd/config.py`; the provider
list there is where DirectML would be added).

## Training (`training/ddtrain.py`, runs on a Kaggle GPU notebook)

One file: prepare, train, score, export. `training/make_notebook.py OUT.ipynb <arguments>` wraps it in a notebook.
The competition data stays on Kaggle; keep the notebook and its outputs private.

- **Honest:** five folds split by driver, so every score is on drivers the model never saw. The epoch count is
  fixed and the last weights are used, so the held-out drivers choose nothing. One fold of the old by-image
  split is run beside it only to show how much that split inflates the score.
- **Fast:** every JPEG is decoded once into a uint8 tensor that lives on the GPU. There is no data loader:
  batches are indexed out of that tensor and augmented on the GPU. Folds run one process per GPU. Training
  starts at low resolution and ends at full resolution.

```
python ddtrain.py --models b0            # fine-tune one backbone, all folds, export ONNX (keys in ARCH)
python ddtrain.py --race r18,b0,reg      # one held-out fold of each: accuracy against seconds
python ddtrain.py --probe dinob,clip     # frozen backbone + one trained layer: one feature pass serves all folds
python ddtrain.py --language             # CLIP with a head written from class descriptions, blended with a trained head
python ddtrain.py --models b0 --smoke    # a tiny end-to-end check
```

A model key takes overrides, for example `r18:epochs=5+bs=256+lr=3e-3`.

`--language` writes `clip_embed.onnx` and `clip_heads.json`; `tools/build_head_model.py` joins the embedding
model and one head into a pair the app can load. The head at alpha 0 is built from the class descriptions
alone: no competition photo is involved in it.
