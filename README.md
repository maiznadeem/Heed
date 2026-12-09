<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/heed-lockup-light.png">
    <source media="(prefers-color-scheme: light)" srcset="brand/heed-lockup-dark.png">
    <img alt="Heed" src="brand/heed-lockup-dark.png" width="300">
  </picture>
</p>

<p align="center"><b>Heed watches a camera pointed at a driver and says, frame by frame, whether they are paying attention.</b></p>

<p align="center">
  <img src="docs/media/heed-hero.gif" width="960" alt="Heed running on a recorded clip: the driver holds a phone to his ear, the panel reads 'On the phone' with its confidence, the class bars and the 60-second timeline update live">
</p>
<p align="center"><sub>Heed on a car its model never saw in training (model v20, trained without this car). Footage: <a href="https://www.kaggle.com/datasets/abdoreldeeb/driver-monitoring-system-dataset">Ala Mahlak Driver Monitoring Dataset</a> by abdoreldeeb (Kaggle), <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Shown inside Heed's interface, scaled and cut to a loop.</sub></p>

---

## What it does

Heed takes a live camera or a video file of a driver and runs an image model on every frame. A local web page shows
what the driver is doing, how sure the model is, and a timeline of the last 60 seconds. Every number, bar, label and
timeline segment on the page comes from the model's output for the frame on screen. Nothing is simulated.

- **Seven states:** attentive, on the phone, eating or drinking, hair and makeup, looking away, yawning, no driver in view.
- **Alert mode:** the model file can carry an alert threshold. Heed then shows a distraction only when it is confident,
  and says "Watching" when it is not. I tuned it to be right when it speaks, at the cost of staying quiet more often.
- **Everything is recorded:** each run writes a session folder with one line per frame (`frames.jsonl`), every state
  change (`events.json`) and the run's settings and model hash (`session.json`).
- **Filmable:** a renderer replays a session through the same page in headless Chrome and writes a 1080p or 4K video.
  Time is virtual, so two renders of one session give identical frames.
- **Measurable:** a scorer compares sessions with hand-labelled clips and reports recall, precision, alert precision
  and confusion matrices.
- **Runs locally:** ONNX Runtime on the graphics card through DirectML when available, otherwise on the CPU.
  The server answers only to localhost.

<table>
  <tr>
    <td width="33%"><img src="docs/media/heed-away.png" alt="Heed showing 'Looking away' while the driver looks down"></td>
    <td width="33%"><img src="docs/media/heed-yawn.png" alt="Heed showing 'Yawning' with its class probabilities and timeline"></td>
    <td width="33%"><img src="docs/media/heed-attentive.png" alt="Heed showing the attentive state on the same car"></td>
  </tr>
  <tr>
    <td align="center"><sub>Looking away</sub></td>
    <td align="center"><sub>Yawning</sub></td>
    <td align="center"><sub>Attentive</sub></td>
  </tr>
</table>
<p><sub>Stills from Heed renders on the same unseen car. Footage: Ala Mahlak Driver Monitoring Dataset by abdoreldeeb (Kaggle), CC BY 4.0, shown inside Heed's interface and scaled.</sub></p>

## Honest numbers

Every number below was measured on people, or cars, that the model never saw in training. The conditions sit next
to each number. Where a result is weak, it says so.

### 1. How you split the data decides the score

This project started from a 2024 notebook on the Kaggle State Farm competition photos. It split the photos by
image, so the same drivers were in training and in the check. I rebuilt the trainer to split by driver, so every
score is on drivers the model has never seen. The epoch count is fixed and the last weights are used,
so the held-out drivers choose nothing.

<p align="center"><img src="docs/media/chart-honest-eval.svg" width="800" alt="Bar chart: EfficientNet-B0 99.7% with drivers shared, 90.6% on unseen drivers; ResNet-18 99.4% and 88.9%"></p>

On the competition photos, 5 folds split by driver (22,424 photos, 26 drivers):

| Model | Accuracy on unseen drivers | Macro-F1 | Whole 5-fold check |
|---|---|---|---|
| EfficientNet-B0, fine-tuned, 6 epochs | 90.6% | 0.901 | 736 s |
| ResNet-18, fine-tuned, 5 epochs | 88.9% | 0.888 | 346 s |
| DINOv2 ViT-B/14, frozen, one trained layer | 85.7% | 0.854 | 128 s |
| CLIP ViT-B/16, frozen, one trained layer | 77.4% | 0.771 | 112 s |
| DINOv2 ViT-S/14, frozen, one trained layer | 76.6% | 0.765 | 64 s |
| CLIP ViT-B/16, head written from class descriptions, no training | 37.4% | 0.332 | 103 s |

The same recipe scored the 2024 way (drivers shared, one fold): B0 99.7%, ResNet-18 99.4%. That gap is the
inflation the old score carried. Heed's own model does not use the competition photos at all. I used them to build
and check the trainer.

### 2. Real video, real cars

Heed's model is trained on real front-facing video: Creative Commons driving vlogs, a two-car dashcam-view dataset
and a driving-simulator dataset (see [Data and licences](#data-and-licences)). Folds are split by person, and each
real car is one group, so a whole car is always unseen when it is tested.

Why a frozen backbone: in the leak-free run (notebook version 12, 65,862 frames, 81 groups), a fine-tuned ResNet-18
learned the car. On the unseen car it scored 31.0% and found the phone with recall 0.24 / precision 0.62. CLIP
ViT-B/16 frozen with one trained layer scored 79.8% there, phone 0.93 / 0.97. The frozen features carry over.

CLIP ViT-B/16 frozen + linear head, corrected labels, notebook version 15 (64,162 frames, 81 groups, 5 folds):

| Held out | Accuracy |
|---|---|
| Everything | 75.5% |
| Vlogs (64 drivers) | 78.2% |
| Simulator (15 people) | 56.0% |
| Car 1 held out | 80.0% |
| Car 2 held out | 73.7% |
| Attentive vs distracted, everything | 83.0% (always "attentive" scores 37.6%) |

### 3. What helps, measured on a local bench

The trainer can save the frozen features, so I can try heads on my own PC with the same folds. The local baseline
matches Kaggle (75.6%).

<p align="center"><img src="docs/media/chart-methods.svg" width="800" alt="Bar chart: baseline 75.6%, stronger regularisation 79.8%, two backbones 83.7%, two backbones with a vote over frames 86.7%"></p>

| Head and features (notebook version 16 features) | All | Vlogs | Sim | Car 1 out | Car 2 out | Attentive vs distracted |
|---|---|---|---|---|---|---|
| CLIP-B, l2 1e-3 (baseline) | 75.6 | 78.5 | 56.0 | 80.0 | 72.5 | 82.6 |
| CLIP-B, l2 1e-2 | 79.8 | 82.4 | 56.0 | 85.8 | 72.9 | 83.6 |
| CLIP-B + CLIP-L, l2 1e-2 | 83.7 | 82.5 | 61.6 | 90.3 | 75.7 | 87.5 |
| CLIP-B + CLIP-L, l2 1e-2, logits averaged over +-5 frames | 86.7 | 82.5 | 69.9 | 93.1 | 75.2 | 89.5 |

- l2 was chosen on these same folds (not nested), so these are a little optimistic.
- The +-5 frame vote runs over simulator clips and car+class sequences, whose boundaries match the labels.
  Vlog frames are not smoothed.
- When it only speaks when sure: CLIP-B + CLIP-L, alert when p(distracted) >= 0.95, over all held-out groups:
  10,700 alerts, precision 0.9956, recall 0.398. With the +-5 frame vote, at 0.9: precision 0.9933, recall 0.512.
- The app runs the single CLIP-B head with l2 1e-2. Two backbones and the vote are on the bench only.

### 4. In the app, on clips it never saw

This is the test that matters most to me: the real app, end to end, with smoothing and the hold, on a car the model
did not see.

<p align="center"><img src="docs/media/chart-alerts.svg" width="800" alt="Bar chart: car 1 unseen, threshold 0.9: precision 1.00, recall 0.47; threshold 0.8: precision 1.00, recall 0.62; car 2 and vlogs unseen, threshold 0.95: precision 1.00, recall 0.01"></p>

**Car 1 unseen** (model v20, trained without car 1 and seven vlog drivers; every third picture of car 1,
8,790 frames, four classes):

| | Threshold 0.9 | Threshold 0.8 |
|---|---|---|
| Alerts | 3,091 | 4,116 |
| Alert precision | 1.00 | 1.00 |
| Alert recall (of 6,646 distracted frames) | 0.47 | 0.62 |
| Alerts on the 2,144 attentive frames | none | none |
| Phone, shown (recall / precision) | 0.95 / 1.00 | 0.99 / 1.00 |
| Looking away, shown | 0.31 / 0.99 | 0.60 / 0.95 |
| Yawning, shown | 0.12 / 1.00 | 0.25 / 1.00 |
| Attentive, shown | 0.19 / 1.00 | 0.32 / 0.97 |
| Frames left as "Not sure" / "Watching" | 60% | 45% |

Raw top-1 on every frame, no threshold: 86%. How much it calls against how often it is right, attentive vs
distracted, from the same sessions (frame level, before the hold; the thresholds were compared on this same test,
so the choice among them is not independent):

| Threshold | Frames called | Right when it calls |
|---|---|---|
| 0.5 | all | 92.5% |
| 0.7 | 72% | 98.1% |
| 0.8 | 56% | 99.53% |
| 0.9 | 40% | 100% |

**Car 2 and vlog clips unseen** (model v19, trained without car 2 and seven vlog drivers; 11 held-out clips,
15,129 frames, threshold 0.95): 88 alerts, all on truly distracted frames (precision 1.00), recall 0.01. Raw, it
finds the phone on car 2 with recall 0.88 / precision 0.98, but eating 0.05, grooming 0.12, looking away 0.08 and
yawning 0.12 recall. This direction is weak, and I say so in [Limits](#limits).

### 5. Speed

<p align="center"><img src="docs/media/chart-training-speed.svg" width="800" alt="Bar chart of training time: 2024 notebook 8 h 25 m 30 s; EfficientNet-B0 736 s; ResNet-18 346 s; frozen backbones 64 to 128 s"></p>

App, CLIP ViT-B/16 model, on my PC:

| | Per frame | Frames a second |
|---|---|---|
| CPU, four threads | 78 ms | 12.8 |
| RX 6700 XT through DirectML, model alone | 10.4 ms | 96 |

In the batch runner on a 2,250-frame clip, median inference was 25 ms on the graphics card against 82 ms on the CPU,
and the whole clip took 73 s (31 frames a second end to end, about 8 before). The shown state was the same on 2,249
of 2,250 frames; the largest probability difference was 0.0025.

## How it works

<p align="center"><img src="docs/media/pipeline.svg" width="960" alt="Pipeline: video frame, frozen CLIP ViT-B/16, trained linear head, smoothing and alert rule, then browser UI and session record"></p>

1. **Frame.** Each frame is cropped to 4:3 (full height; `--crop-x` places it) and squashed to 224 x 224.
   The page dims the video outside the crop, so you see what the model sees.
2. **Frozen backbone.** CLIP ViT-B/16 turns the frame into general image features. Nothing in it is trained.
3. **Head.** One linear layer maps those features to seven classes. This is the only part that learns from
   driving data, which is why a full 5-fold check takes seconds once the features exist.
4. **Over time.** Probabilities are averaged with an exponential moving average (time constant 0.6 s). The shown
   state changes only after a new state has held for 0.5 s. In alert mode, a distraction is shown only when the
   distracted share of the probability reaches the model's threshold; otherwise the page says "Watching".
5. **Out.** The page gets the state over a WebSocket. The same state is written to `frames.jsonl`, one line per
   frame, so every run can be scored and re-rendered later.

A model is a pair of files in `models/`: `<name>.onnx` (frames in, logits out, normalisation inside the graph) and
`<name>.json` (classes, labels, temperature, optional `alert_threshold`, what it was trained without).

## Run it

There are no model weights in this repo. Train your own (next section), or use the stand-in model to check that
everything runs. The stand-in has random weights and the page says so.

Needs Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). On Windows the install picks
`onnxruntime-directml`; elsewhere plain `onnxruntime`.

```bash
uv sync                                        # creates .venv with the app and dev dependencies
uv run python tools/make_standin_model.py      # writes models/standin_random.onnx + .json
uv run python -m pytest -q                     # smoothing, crop, records, Host/Origin checks, render schedule, scoring
```

**On a video file** (plays at the clip's own frame rate; opens the page at http://127.0.0.1:4873/):

```bash
uv run python -m ddd --source path/to/clip.mp4 --model models/standin_random --loop --out sessions
```

**On a live camera** (camera index 0; the raw camera video is saved in the session folder as `camera.mp4`):

```bash
uv run python -m ddd --source 0 --model models/standin_random --out sessions
```

Other options: `--port`, `--no-browser`, `--crop 4:3|none`, `--crop-x 0..1`. Space pauses, F goes full screen,
Ctrl+C stops and closes the session. `DDD_PROVIDER=cpu` forces the CPU.

**Every frame, as fast as possible, no server** (timestamps are frame index / source fps):

```bash
uv run python -m ddd.batch --source path/to/clip.mp4 --model models/standin_random --out sessions
```

**Render a film** of a recorded session (1920x1080, or 3840x2160 with `--scale 2`; `--start`/`--end` are session
seconds). No model runs: the picture comes from the source video, the numbers from `frames.jsonl`.

```bash
uv run python -m ddd.render --session sessions/<session folder> --out film.mp4 --fps 60 --start 20 --end 32
```

The renderer needs Google Chrome and ffmpeg on the PATH. It currently looks for Chrome at the default Windows path
and keeps its temporary Chrome profile in a folder set at the top of `ddd/render.py` (`CHROME`, `SCRATCH`); change
those two lines for your machine.

**Measure** recorded sessions against hand labels:

```bash
uv run python -m ddd.measure --labels labels.json --sessions sessions --out report
```

The labels file is `{"clips": [{"file": "<video file name>", "segments": [{"start_s", "end_s", "class"}]}]}`, where
`class` is one of the model's class ids (for example `"phone"`). It writes `measure.md` and `measure.json`: per class
recall and precision for the raw top-1 and for the shown state, "Not sure" counted separately, alert precision and
recall in alert mode, and confusion matrices. A class with no footage says "no footage", never 0.

Without `--out`, sessions go to a folder set in `ddd/config.py` (`DEFAULT_OUT`), which is a path on my machine.

## Train it

`training/ddtrain.py` is one file that prepares the data, trains, scores every fold and exports ONNX. It runs on a
Kaggle GPU notebook; `training/make_notebook.py` wraps it:

```bash
python training/make_notebook.py heed.ipynb --data=heed --probe clip --l2 0.01 --alert 0.9
```

Upload the notebook, attach the datasets and turn on a GPU. With `--data=heed` it reads three attached sources: the
vlog frames (a `labels.csv` beside the frames), the Ala Mahlak set and the Driver Activity Dataset. Without `--data`
it reads the competition photos.

| Mode | What it does |
|---|---|
| `--probe clip` | Frozen backbone + one linear layer, all folds. One feature pass serves every fold. Keys: `clip`, `clipl`, `dinos`, `dinob`, `dinol`, `siglip`. This is how Heed's model is made. |
| `--models b0` | Fine-tune one backbone, all folds, export ONNX. Keys: `r18`, `r34`, `reg`, `cnxn`, `b0`, `b3`, `cnx`. Overrides per key, for example `r18:epochs=5+bs=256+lr=3e-3`. |
| `--race r18,b0,reg` | One held-out fold of each backbone: accuracy against seconds. |
| `--language` | CLIP with a head written from class descriptions, blended with a trained head. `tools/build_head_model.py` turns one blend into an app model. |
| `--smoke` | A tiny end-to-end check before a real run. |

Useful options: `--l2` (weight penalty of the linear head), `--alert` (writes `alert_threshold` into the model
JSON), `--final-without "group;group"` (leaves people or a car out of the exported model, so you can test it in the
app on something it never saw; that is how the car tests above were done), `--save-features` (writes the frozen
features for experiments off the GPU), `--crop-person`, `--reuse` (skip preparing the frames again in the same
session), `--folds`, `--epochs`, `--seed`.

The run writes `driver_<key>.onnx` and `driver_<key>.json` plus a `runs_*.json` record with every fold's scores.
Copy the pair into `models/` and pass `--model models/driver_<key>`.

Where the speed comes from (measured on the competition photos): every JPEG is decoded once, 22,424 photos in 27 s,
into one uint8 tensor that lives on each GPU. There is no data loader: batches are indexed out of that tensor and
augmented on the GPU. Folds run side by side, one process per GPU. Training starts at 128 px and ends at full
resolution for the last two epochs. With a frozen backbone, one forward pass serves all five folds and a fold then
costs about one second.

## Data and licences

No frames, photos or model weights from any of these sources are in this repo, except the four demo renders in
`docs/media/`, credited below.

| Source | What it is | Licence | Used for |
|---|---|---|---|
| [Ala Mahlak Driver Monitoring Dataset](https://www.kaggle.com/datasets/abdoreldeeb/driver-monitoring-system-dataset) (abdoreldeeb, Kaggle) | Real cars, camera on the dash facing the driver, two cars, parked. Safe 6,858, phone to ear 7,316, looking away 7,030, yawning 6,929 | CC BY 4.0 | Training and the unseen-car tests; the demo media here |
| [Driver Activity Dataset](https://www.kaggle.com/datasets/guanhualee/driver-activity-dataset) (guanhualee, Kaggle) | A driving-simulator rig, 15 people; camera o02, the front view | CC BY-SA 4.0 | Training, reported separately as "simulator" |
| Creative Commons driving vlogs from YouTube | 73 vlogs, 64 drivers, labelled by hand | CC BY | Training; frames kept in a private Kaggle dataset |
| State Farm Distracted Driver Detection (Kaggle competition) | Competition photos, 26 drivers | Competition rules | Building and checking the trainer only. Not in Heed's model, not in this repo |

Left out after looking at the images: "Multi-Class Driver Behavior" and "Revitsone 5-class" (they are the competition
photos under other names), and several sets that mix in copies of other datasets or fleet footage of identifiable
drivers. After that, the two Ala cars and the simulator set were the only clean open in-cabin sources I found. The
larger multi-car sets are released for research use under agreements I have not signed.

## Limits

- **Eating and grooming on unseen drivers do not work yet.** On vlog drivers left out of training (notebook version
  15): eating or drinking recall 0.04 / precision 0.31 (338 frames), grooming 0.07 / 0.31 (297 frames), phone in the
  vlogs 0.09 / 0.09 (90 frames).
- **Weak on the second car and on vlog drivers in the app.** With car 2 and vlog clips unseen, alerts are right when
  they fire but catch 1% of distracted frames (section 4).
- **The small car's score is unstable.** Car 2 held out moved from 48.8% (version 13) to 73.7% (version 15) with the
  same model family and different fold partners and labels.
- **The real-car skill comes from the other car.** When both cars were held out together, accuracy on them was 25.4%.
  Two cars is not many.
- **The simulator is hard for it:** 56.0% held out.
- **One unseen car in the app test.** The car 1 results come from one car in one direction, and the threshold
  comparison was made on that same test.
- **Labels are approximate.** Vlog labels come from small contact-sheet frames. A blind second look at 1,615 of them
  agreed with the first label on 49.2%. The corrections are applied from notebook version 15 on.
- **Not tested with a live camera.** Camera input is implemented but I have only run recorded video.
- Two paths are still set for my machine (`ddd/render.py`, `ddd/config.py`); see [Run it](#run-it).

## Credits

- **Demo footage** in `docs/media/` (`heed-hero.gif`, `heed-away.png`, `heed-yawn.png`, `heed-attentive.png`):
  [Ala Mahlak Driver Monitoring Dataset](https://www.kaggle.com/datasets/abdoreldeeb/driver-monitoring-system-dataset)
  by abdoreldeeb on Kaggle, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: frames shown
  inside Heed's interface with the model's output drawn around them, scaled down, and cut to a short loop.
- **Training data:** the Ala Mahlak set (CC BY 4.0), the Driver Activity Dataset by guanhualee
  ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), and the creators of 73 Creative Commons driving vlogs.
- **Backbones:** CLIP by OpenAI and DINOv2 by Meta, loaded through [timm](https://github.com/huggingface/pytorch-image-models).
- **Software:** ONNX Runtime, FastAPI, Uvicorn, OpenCV, NumPy, Pillow, PyTorch, ffmpeg, Chrome.

## Licence

TODO (owner): choose a licence for the code before publishing. Until one is added, no licence is granted.
The datasets and demo footage keep their own licences, listed above.
