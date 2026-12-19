# FUSE: the app's alert OR a temporal student

FUSE adds a second way to raise an alert. It never takes one away. For each moment t:

```
alert(t) = app alert(t)  OR  s(t) >= tau
```

- **The app alert.** Alert mode as shipped (`alert_threshold` in the model JSON, the smoother unchanged). It alerts when the
  shown class has a distracted tone (phone or warn). FUSE never delays or changes it.
- **The student.** A small temporal transformer (`tools/fuse_student.py`) that reads a strip of 9 per-frame tokens at
  t - 1 s, t - 0.75 s, ..., t + 1 s (0.25 s apart; tile 4 is t itself). So the decision for t exists only once the frame at
  t + 1 s has arrived.
  - Its output is a softmax over 7 heads: attentive, phone, eat_drink, groom, away, yawn and no_driver.
  - Its score is `s = sum(p[1:6]) / (sum(p[1:6]) + p[0])`. The no_driver head is in p but not in s.
  - With several fold models, p is the MEAN of their softmax probabilities.
- **The name.** The app's shown class when the app alerts, else the student's argmax among heads 1..5.
- **No idle gate, no hold, no extra smoothing on the student channel.** The strip already spans 2 s. The record carries each
  0.25 s moment's decision exactly as the rule gives it.

FUSE is **off** unless the model JSON has a `fuse` block. Without the block the app runs exactly as before: the same ONNX
session, the same records, no new keys.

FUSE_V, a variant with a vision-language verifier, is **experimental and off** (see the end).

## Enable it

Add two keys to the JSON of a two-tower app model (`docs/fuse-model.example.json` has a full example):

```json
"alert_threshold": 0.8,
"fuse": {"student": ["fuse_student_k0.onnx", "fuse_student_k1.onnx"], "tau": 0.97, "combine": "mean",
         "face": {"yunet": "yunet.onnx", "landmarker": "face_landmarker.task", "facex": "driver_clip.onnx"}}
```

- **Required.** `student` (one path or a list; a list means the mean of their softmax) and `tau` (0 < tau < 1).
- **Optional.** `combine` (only `"mean"`) and `face` (these file names by default, except `facex`, which defaults to
  `facex.onnx`).
- Paths are relative to the model JSON.
- FUSE needs alert mode (`alert_threshold`).
- A JSON with both a `fuse` and a `fusev` block is refused.

Then install the extra and run the app as usual:

```bash
uv sync --extra fuse          # onnx and mediapipe==1.3.0
uv run python -m ddd --source path/to/clip.mp4 --model models/<your fuse model>
uv run python -m ddd.batch --source path/to/clip.mp4 --model models/<your fuse model> --out sessions
```

`session.json` records the parsed `fuse` block. Each frame in `frames.jsonl` gets `fuse` (below).

## The model files (none are in this repo)

This repo ships no weights. FUSE needs, beside the model JSON:

| file | what | where to get it | licence |
|---|---|---|---|
| the app model (`.onnx` + `.json`) | Two frozen towers, CLIP ViT-B/16 and ViT-L/14, plus a linear head: `training/ddtrain.py --probe clip+clipl --alert 0.8`. FUSE reads the towers' features from its internal node `/feats/Concat_output_0`. | train it (README, "Train it") | yours |
| `facex` | The CLIP ViT-B/16 face tower: any `--probe clip` model from `training/ddtrain.py` (for example `driver_clip.onnx`). Only its frozen backbone is used, read at node `/feats/Concat_2_output_0`; its head is ignored. | train it | yours |
| `fuse_student_k*.onnx` | The student fold models. The network is `tools/fuse_student.py`; `tools/export_student.py` turns a trained checkpoint into this ONNX and refuses unless it matches torch on >= 500 strips. The student's training run is not part of this repo. | your own training | yours |
| `yunet.onnx` | OpenCV Zoo YuNet face detector, `face_detection_yunet_2023mar.onnx` (232,589 bytes, sha256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`) | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet | MIT |
| `face_landmarker.task` | Google MediaPipe Face Landmarker, float16 v1 (3,758,596 bytes, sha256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`) | https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task | Apache 2.0 |

- The two internal nodes (the app model's `/feats/Concat_output_0` and the face tower's `/feats/Concat_2_output_0`) are
  added as session outputs when the app loads; this is why FUSE needs `onnx`.
- The two-tower model then still runs once per frame: one pass gives the app's logits and the student's W.
- A 1.5 GB two-tower model briefly takes about 3 GB of RAM more while it loads.

## How it works

```
camera / file frame (t, BGR)
  |
  +--> Model.infer (one forward pass) --> logits -> Smoother (alert mode) -> state["shown"]  ------+ app alert (now)
  |                                   \-> W = /feats/Concat_output_0 (3584), a second output      |
  |                                       of the same session (Model.feats)                        |
  +--> StripBuffer.push(t, (frame, W, app alert, app class))                                       |
  |      The frame nearest each 0.25 s grid time (+-0.125 s, else the tile is missing). Each tile   |
  |      is made once (4 Hz, whatever the fps):                                                    |
  |        token = W ++ ddd.face.FaceTokens(4:3 view) = W 3584 | FACEX 1536 | LMK56 56 | GEOM 13  |
  |      The strip for moment m is complete when grid time m + 1 s is final (1 s look-ahead)       |
  |        v                                                                                       |
  |      student(s) (x [9, 5189], ok [9]) -> mean softmax -> s(m)                                  |
  |        v                                                                                       |
  |      moment m: student_alert = s >= tau; app_alert = the app at m's own tile;                  |
  |                alert = app_alert OR student_alert; name                                        |
  |                                                                                                v
  +---------------------------------------------------------------------> state["fuse"] = {alert, source, name, s,
                                                                                            t_moment, moments: [...]}
```

### `state["fuse"]`, per frame

- **`moments`: the per-grid record.** Every moment decided on this frame (usually 0 or 1), each
  `{t, s, tiles, student_alert, app_alert, alert, name}`.
  - `app_alert` is the app's state at the frame chosen for that moment's own tile. When that tile has no frame within
    0.125 s it is null, and then `alert` = `student_alert`.
  - `tiles` counts the strip tiles that had a frame; the rest go to the student masked.
- **`alert`, `source`, `name`: what to show now.** The app's state on this frame OR the latest moment's student alert,
  which is 1 s old because of the look-ahead.
  - `source` is "app", "student" or null. The app wins both the source and the name.
  - `s` and `t_moment` belong to that latest moment.
- **What the page shows.** With a `fuse` block the page shows FUSE's decision, not the smoother's: the class `name`
  (the model's label; "Watching" when FUSE does not alert) with a small tag for its `source`: "app", "temporal" (the
  student) or "yawn". A student-only alert shows the student's `s` as its number; otherwise the number is the app's
  probability of that class. The strip and the log follow FUSE's changes, and the log row carries the tag.
  `ddd.core.display_alert` is the same rule in Python, and `ddd.render` checks every drawn frame against it
  (`fuse_on_page` in its `.frames.jsonl`). Without a `fuse` block the page, the records and the films are unchanged.

### The token

- **W (3584):** the app's 4:3 view squashed to 224, through the two-tower model: CLIP-B/16 [CLS ++ patch mean] / its L2 norm
  ++ CLIP-L/14 [the same] / its L2 norm.
- **FACEX (1536):** the raw CLIP-B/16 [CLS ++ patch mean] of the driver's face.
  - The driver is the largest face YuNet finds on the 4:3 view: score >= 0.6, detected at <= 640 px.
  - The crop is a square 1.6x the box, black outside the view, RGB, Pillow bilinear to 224. With no face it is all zeros.
- **LMK56:** MediaPipe Face Landmarker (image mode) on the 256-px crop: 52 blendshapes, then yaw, pitch and roll, then found
  = 1. With no face mesh it is all zeros.
- **GEOM (13):** the face box, its score and its 5 points (`ddd.face.geometry`). With no face it is `[0] * 12 + [1]`.
- **Strip timing** (`StripBuffer`): grid slot g holds the frame nearest g x 0.25 s, so any frame rate works, including an
  irregular one. A slot is final once a frame at or after its grid time arrives. Memory: about 3 s of tiles.

## CPU and GPU

- The app's providers apply to every FUSE session: DirectML first on Windows when installed, else the CPU.
  `DDD_PROVIDER=cpu` forces the CPU.
- **Per frame:** the two-tower model, as without FUSE. W comes from the same pass.
- **Per 0.25 s tile:** YuNet, MediaPipe and the CLIP-B face tower on the crop, then each student fold model.
  - A student fold model takes about 0.8 ms on one CPU thread.
  - The face step runs in the pipeline thread on the frames that land on grid tiles. If it makes a frame late, the file
    pipeline skips frames as it already does, and the record shows those skips.
- **A FUSE-only alert appears about 1 s after its moment,** because of the strip's look-ahead. App alerts are not delayed.
- **Measured on a CPU** (`ddd.batch`, `DDD_PROVIDER=cpu`, 4 threads, a 10 s 1080p clip at 30 fps): 300 frames in 374 s,
  about 1.25 s a frame. The two-tower model took 1.18 s of that; FUSE's face step and students at 4 Hz, plus decoding,
  added under 70 ms a frame on average. On a GPU the two-tower model is the part that speeds up (about 10 ms for CLIP-B on
  an RX 6700 XT with DirectML).

## How it was checked

- **Export.** Each student fold model's ONNX matches torch on 500 real strips: max softmax difference 7.1e-7, the same argmax
  on 500 / 500.
- **Tokens.** The app's token code reproduces the training features exactly on identical decoded pixels, on 561 reference
  rows from seven sources: W cos >= 0.999994, FACEX >= 0.999998, GEOM diff <= 0.00095.
  - A separate frame-selection gap is known and reported: on some long videos the training features' seek-based reader
    landed 1 to 3 frames from the frame the app decodes.
- **Decisions.** Running the app's own path over the evaluation units reproduces the evaluated student's decisions on the
  still-image route, and on the video route when the frames are the same (PASS on exact frames). The earlier video gap traced
  to an offset in the stored evaluation tokens, not to the app.
- **Held-out test.** On a held-back set of posed in-car drivers the model never saw (214 distraction events, 48 attentive
  clips), FUSE caught 62.2% of events against 40.2% for the app alone: +22.0 points [16.3, 27.9]. It added no false alerts
  (0 of 48 attentive clips). That set is posed, so it says nothing about naturalistic driving.
- **Unit tests:** `tests/test_fuse.py`, `tests/test_face.py`, `tests/test_export_student.py` and `tests/test_fusev.py`.

## The YAWN cue (optional, off)

```
alert now = app alert  OR  student alert  OR  yawn cue
yawn cue  = jawOpen > 0.5 on every 100 ms grid sample of the last 1.0 s (10 samples in a row)
```

It is the published-cue rule from the dev scoreboard's card (CARD-PROVEN 2b: the open-source 1-1.4 s practice; the threshold
is not proven). `ddd/yawn.py` computes it exactly as the card's signal extractor and rule engine did:

- **Samples.** The absolute 100 ms grid. Grid time g ms takes the frame nearest to it: for a file, frame
  `int(round(g / 1000 * fps))` (the extractor's expression, ties to the even frame); for a camera, the nearest frame by time.
  A grid time whose frame is skipped has no sample.
- **Face.** MediaPipe Face Landmarker on the full frame, VIDEO mode (timestamp = g), `num_faces` 2, blendshapes and
  transformation matrixes on, default confidences. The driver is the face with the largest landmark box. jawOpen is its
  blendshape, read at 4 decimals (the precision the rule was measured on).
- **Timer.** A sample with no face, a closed jaw or a missing grid time ends the run. The cue alerts while the run is
  >= 10 samples. The state at t is the sample at the last grid time <= t.
- **Name.** The model's `yawn` class, when neither the app nor the student alerts. The per-grid `moments` are unchanged.
- **Cost.** One more landmarker pass at 10 Hz on the full frame.

Turn it on with a `yawn` entry in the `fuse` block (both keys optional; these are the defaults). The model's classes must
include `yawn`:

```json
"fuse": {"student": [...], "tau": 0.97, "yawn": {"jaw_open": 0.5, "hold_s": 1.0}}
```

- Each frame's `state["fuse"]` then also has `yawn: {jaw_open, run_s, alert}` (`jaw_open` null without a face), and
  `source` can be "yawn". session.json records the parsed entry.
- **Without the entry nothing changes:** the same records, byte for byte, as before this cue (`tests/test_yawn.py`).
- **What it measured (dev, not a ship result).** On the dev scoreboard, FUSE + this cue caught 27.9% of night-IR (NITYMED)
  events against 3.9% for FUSE (+24.0 points [20.0, 28.3]) and 42.3% of yawns against 24.7% (+17.6 [14.5, 20.7]). It added no
  false alert on the 2,362 strict attentive rows. That dev set has been used heavily; a ship decision needs the sealed test.
- **The one known difference from the measured run.** The extractor started a fresh landmarker for each 60 s window before a
  scored moment; the app runs one landmarker over the whole stream, so MediaPipe's tracking history can differ.
- **Checks.** `tests/test_yawn.py` (timer edges, grid sampling at 15 / 30 fps, the OR and its names, off = byte-identical)
  and `tests/test_yawn_parity.py` (the timer against the card's rule engine on synthetic jawOpen; it needs pandas and
  `proven_rules.py`, else it skips).

## FUSE_V (experimental, off)

```
alert(t) = app alert(t)  OR  (student s(t) >= 0.50  AND  verifier p_yes(t) >= 0.50)
```

- **The verifier.** A vision-language model (Qwen3-VL-2B with a LoRA), asked "Is the driver distracted?" about strip tiles 0,
  2, 4, 6 and 8. Each tile is the app's 4:3 view at 448 x 336, JPEG q90. Its score is
  `p_yes = sigmoid(logit "yes" - logit "no")`.
- **How it runs.** In one background thread, only when the student triggers: no trigger when no_driver dominates, at most one
  check in flight, a re-check of an ongoing episode at most every 4 s, and the answer cached per episode. A FUSE_V-only
  alert holds the app's `min_hold`.
- **It cannot run yet.** Its verifier runtime is not included: `ddd.fusev.load_verifier` raises NotImplementedError. It did
  not pass the evaluation FUSE passed, so it stays off.
- Its block is `"fusev": {"student": "...onnx", "verifier": "<dir>", "s_low": 0.5, "v_min": 0.5, "recheck_s": 4.0,
  "episode_gap_s": 1.0, "face": {...}}`, and its output goes to `state["fusev"]`.

## Files

| file | what |
|---|---|
| `ddd/fuse.py` | StripBuffer, the TokenSource and StudentModel interfaces with fakes, AppTokenSource, OnnxStudent, MeanStudent, FuseRunner, fuse_config, runner_for |
| `ddd/face.py` | the driver's face: YuNet, GEOM, the crops, MediaPipe LMK56, the FACEX tower (FaceTokens) |
| `ddd/yawn.py` | the YAWN cue: GridSampler, JawTimer, MPJaw, YawnCue (on with the fuse block's `yawn` entry) |
| `ddd/fusev.py` | FUSE_V (experimental): the verifier interface, AsyncVerifier, FuseV, FuseVRunner, fusev_config |
| `ddd/model.py` | `with_outputs`; with a fuse or fusev block, W is a second output of the app session (`Model.feats`) |
| `ddd/core.py` | `Processor(..., fuse=None)`: when a runner is given, `state[runner.key]` |
| `ddd/batch.py`, `ddd/pipeline.py`, `ddd/record.py` | build the runner from the model JSON; session.json records the block |
| `tools/fuse_student.py`, `tools/export_student.py` | the student network; checkpoint -> ONNX, checked against torch |
| `docs/fuse-model.example.json` | an example model JSON with a `fuse` block |
