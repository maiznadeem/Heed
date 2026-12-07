# Distracted driver detector

Takes a live camera or a video file of a driver, runs an ONNX image classifier on every frame, and shows what the
driver is doing (10 classes) with the model's own confidence. Every number, label, bar, timeline segment and log
row on the page is computed from the model's output for the frame on screen. Nothing is simulated.

## Setup (Windows, PowerShell)

```powershell
$env:UV_CACHE_DIR = "G:/Code/DistractedDriver/.uv-cache"   # keep uv's cache inside the repo
uv venv --python 3.14 .venv
uv pip install --python .venv/Scripts/python.exe fastapi "uvicorn[standard]" onnxruntime opencv-python-headless numpy pillow
uv pip install --python .venv/Scripts/python.exe pytest onnx           # dev: tests and the stand-in model
```

## Models (not in this repo)

A model is a pair in `models/`: `<name>.onnx` + `<name>.json`. The JSON:

```json
{"model": "efficientnet_b0", "file": "driver_b0.onnx", "input_name": "frames", "output_name": "logits",
 "input": "float32 NCHW RGB 0..255, frame squashed to size x size (bilinear)", "size": 224,
 "classes": ["c0", "...", "c9"], "labels": ["Safe driving", "...", "Talking to passenger"],
 "temperature": 1.0, "held_out_driver_accuracy": null}
```

- Preprocessing: BGR frame to RGB, squash (no crop, no letterbox) to size x size with bilinear, float32 NCHW, values 0..255.
  Normalisation is inside the ONNX graph.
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

# options: --port 4873 (falls back to a free port above 4800)  --out DIR  --no-browser
```

The page is at `http://127.0.0.1:4873/` (opened automatically unless `--no-browser`). Keys: Space pauses/resumes
the pipeline, F toggles fullscreen. Ctrl+C stops the camera, files and server and finalises the session.

Batch (no server, no real-time pacing, every frame; timestamps = frame index / source fps):

```powershell
.venv/Scripts/python.exe -m ddd.batch --source path/to/clip.mp4 --model models/standin_random --out DIR
```

## Sessions

Each run writes `<out>/<YYYYMMDD-HHMMSS>-<source>/` (default `--out`:
`G:/Claude/workspace/distracted-driver/scratch/detector/sessions`):

- `session.json`: model JSON + sha256 of the onnx, source, smoothing config, app commit, start/end, onnxruntime
  version/providers/threads, frames processed and any frames skipped because inference could not keep up.
- `frames.jsonl`: one line per processed frame, the same state the page receives:
  `{i, t, src_frame, probs_raw[10], probs[10], top, shown, shown_conf, since_t, fps, infer_ms, event}`.
- `events.json`: every change of the shown state `{t, class, conf}`; class -1 is "Not sure".
- `camera.mp4`: camera sources only.

## Smoothing (`ddd/smoothing.py`, settings in `ddd/config.py`)

- EMA over probabilities, `alpha = 1 - exp(-dt / tau)`, `tau = 0.6 s`.
- The shown class changes only after another class has been the top smoothed class for `min_hold = 0.5 s`.
- If the top smoothed probability stays under `unsure_below = 0.40` for `min_hold`, the state is "Not sure".

## Tools and tests

- `tools/make_stills_clip.py`: the plumbing-test clip from ten generated stills (not an accuracy test).
- `.venv/Scripts/python.exe -m pytest -q`: smoothing, preprocessing and the session record.

ONNX Runtime runs on the CPU provider with 4 intra-op threads and 1 inter-op thread (`ddd/config.py`; the provider
list there is where DirectML would be added).
