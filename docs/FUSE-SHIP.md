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

An optional third channel, **the away channel** (FUSE2), is off unless the `fuse` block also has an `away` block (see "The
away channel" below).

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

## The away channel (FUSE2, optional)

With an `away` block inside the `fuse` block, a third channel joins the OR. For each moment t:

```
alert(t) = app alert(t)  OR  s(t) >= tau  OR  q(t) >= tau_away
```

- **The away heads.** Networks of the student's shape (`tools/fuse_student.py` with one output) on the same 9-tile strip
  and the same tokens. Each gives one logit; `q` is the MEAN of the heads' sigmoid probabilities.
- **The name.** The app's shown class when the app alerts; else the student's argmax among heads 1..5 when the student
  alerts; else (the away channel alone) the model's own `away` class, so the page shows that class's `labels` / `short`
  entry ("Looking away" in the example). A model without an `away` class is refused.
- **No idle gate, no hold, no extra smoothing** on the away channel either.
- **What each channel adds.** The student channel's added catches are on non-phone behaviours. Phone-use alerts come from
  the app's own channel through the OR, so FUSE2's phone recall equals the app's.
- **The block.**

  ```json
  "fuse": {"student": [...], "tau": 0.92, "combine": "mean", "face": {...},
           "away": {"heads": ["fuse_away_k0.onnx", "fuse_away_k1.onnx"], "tau": 0.93, "combine": "mean"}}
  ```

  - **Required.** `heads` (a non-empty list of paths, relative to the model JSON) and `tau` (0 < tau < 1).
  - **Optional.** `combine` (only `"mean"`). Unknown keys are refused.
- **The record.** Each moment also carries `q` and `away_alert`, and `alert` = `app_alert` OR `student_alert` OR
  `away_alert`. The live state's `source` can be `"away"`, and it has the latest moment's `q`.
- **Without an `away` block** FUSE runs exactly as above: the same decisions and the same record, byte for byte
  (`tests/test_fuse.py` pins it).
- **Export.** `tools/export_student.py` takes an away checkpoint `away_f<frac>_k<fold>.best.pt`: the ONNX has the student's
  inputs and `logits` [1, 1], and it is refused unless its sigmoid matches torch within 1e-4 on >= 500 strips (and, with
  `--tau`, gives the same decision on every strip).
- **Cost.** About 0.8 ms per head per 0.25 s tile on one CPU thread, like a student fold model.

## The model files (none are in this repo)

This repo ships no weights. FUSE needs, beside the model JSON:

| file | what | where to get it | licence |
|---|---|---|---|
| the app model (`.onnx` + `.json`) | Two frozen towers, CLIP ViT-B/16 and ViT-L/14, plus a linear head: `training/ddtrain.py --probe clip+clipl --alert 0.8`. FUSE reads the towers' features from its internal node `/feats/Concat_output_0`. | train it (README, "Train it") | yours |
| `facex` | The CLIP ViT-B/16 face tower: any `--probe clip` model from `training/ddtrain.py` (for example `driver_clip.onnx`). Only its frozen backbone is used, read at node `/feats/Concat_2_output_0`; its head is ignored. | train it | yours |
| `fuse_away_k*.onnx` | The away heads (only with an `away` block). The network is `tools/fuse_student.py` with one output; `tools/export_student.py` exports them like the student. | your own training | yours |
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
- The page does not draw `state["fuse"]` yet. It is in the record and in the state the page receives.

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
- **The away channel** has unit tests (parsing, the OR rule and its names, the byte-identical pin without it); its own
  evaluation is not reported here.
- **Unit tests:** `tests/test_fuse.py`, `tests/test_face.py`, `tests/test_export_student.py` and `tests/test_fusev.py`.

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
| `ddd/fuse.py` | StripBuffer, the TokenSource and StudentModel interfaces with fakes, AppTokenSource, OnnxStudent, OnnxAway, MeanStudent, FuseRunner (with the optional away channel), fuse_config, runner_for |
| `ddd/face.py` | the driver's face: YuNet, GEOM, the crops, MediaPipe LMK56, the FACEX tower (FaceTokens) |
| `ddd/fusev.py` | FUSE_V (experimental): the verifier interface, AsyncVerifier, FuseV, FuseVRunner, fusev_config |
| `ddd/model.py` | `with_outputs`; with a fuse or fusev block, W is a second output of the app session (`Model.feats`) |
| `ddd/core.py` | `Processor(..., fuse=None)`: when a runner is given, `state[runner.key]` |
| `ddd/batch.py`, `ddd/pipeline.py`, `ddd/record.py` | build the runner from the model JSON; session.json records the block |
| `tools/fuse_student.py`, `tools/export_student.py` | the student network (and the away head, one output); checkpoint -> ONNX, checked against torch |
| `docs/fuse-model.example.json` | an example model JSON with a `fuse` block (and its optional `away` block) |
