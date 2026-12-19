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
    <td width="33%"><img src="docs/media/heed-away.png" alt="Heed showing 'Looking away' while the driver looks to the side"></td>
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
real car is one group, so a whole car is always unseen when it is tested. The two-car set stores about every other
picture mirrored left to right (see [section 5](#5-a-correction-mirrored-pictures)). The mirrors stay inside their
own car and a whole car is held out together, so nothing leaks, but the figures in sections 2 and 3 are frame-level
figures on a set that is half mirrored copies.

Why a frozen backbone: in the leak-free run (notebook version 12, 65,862 frames, 81 groups), a fine-tuned ResNet-18
learned the car. Over the two real cars, each tested while unseen, it scored 31.0% and found the phone with recall
0.24 / precision 0.62. CLIP ViT-B/16 frozen with one trained layer scored 79.8% on the same test, phone 0.93 / 0.97.
That figure pools a large car and a small one; per car it is in the table below. The frozen features carry over.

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
- The two-backbone model also ran on Kaggle (notebook version 21): 83.6% over all held-out groups, matching the
  bench. Exported as one model it runs at 19 frames a second on the graphics card. Through the app on the
  true-orientation car 1 clips at threshold 0.8 it raised 1,457 alerts, all on frames the dataset labels as distracted, and caught 47% of the distracted
  frames, against 1,910 alerts and 62% for the single head: slightly better on the phone (99% against 97%), worse on
  looking away (30% against 51%) and yawning (2% against 25%). So I did not ship it.
- The app runs the single CLIP-B head with l2 1e-2. The vote is on the bench only.

### 4. In the app, on clips it never saw

This is the test that matters most to me: the real app, end to end, with smoothing and the hold, on a car the model
did not see.

<p align="center"><img src="docs/media/chart-alerts.svg" width="800" alt="Bar chart: car 1 unseen, threshold 0.8: alert precision 1.00 against the dataset folder labels, alert recall 0.62; shown as a distraction: phone 0.97, looking away 0.51, yawning 0.29; no alert on any attentive frame"></p>

**Car 1 unseen** (model v20, trained without car 1 and six vlog drivers; alert threshold 0.8; every sixth picture
of car 1, true orientation only, played at 10 a second; 4,164 frames, four classes):

| | Car 1, threshold 0.8 |
|---|---|
| Alerts | 1,910 |
| Alert precision | 1.00 |
| Alert recall (of 3,092 distracted frames) | 0.62 |
| Alerts on the 1,072 attentive frames | none |
| Phone, shown (recall / precision) | 0.97 / 1.00 |
| Looking away, shown | 0.51 / 0.95 |
| Yawning, shown | 0.25 / 1.00 (0.29 shown as any distraction) |
| Attentive, shown | 0.35 / 0.98 |
| Frames left as "Watching" | 45% |

**Which key these figures use.** Every precision figure for the car 1, car 2 and FORM clips in this README is
scored against the datasets' own folder labels, which name a whole picture sequence ("Yawning", "Using Phone", ...).
I later checked all 868 frames of the car 1 yawning clip one by one: 644 show a real yawn and 224 show the driver
smiling, talking or with a closed mouth. The last 207 frames of that clip (from 66.2 s) turn out to be single pictures
from many different recordings in a row, a slideshow rather than video; no model raises an alert anywhere in that
stretch. In the 661 frames that are real video, 487 show a real yawn. Against the frame-exact key, 69 of v20's 252
alert frames in the yawning clip fall on a frame where the driver is not yawning: 68 of them in the second after a
yawn ended (the alert stays up while the smoothing and the hold catch up), and one at 25.1 s, 1.1 s after one yawn and
0.1 s before the next. So the accurate wording is: **every alert came during a real distraction or within about a
second after it**; none fell on the 1,072 attentive frames. The phone, looking-away and attentive clips are single
sustained behaviours and were not frame-checked. Against the frame-exact key, v20 shows a real yawn as a distraction
on 183 yawning frames: 28% of all 644, or 38% of the 487 in real video.

Raw top-1 on every frame, no threshold: 87%. When the app is not sure it says "Watching", and it says so often: it
is built to be right when it speaks. This is one car in one direction (see [Limits](#limits)).

**The threshold decides how often it speaks.** Same model, same four clips, only the alert threshold changed:

| Threshold | Alerts | Alert precision | Alerts on attentive frames | Distracted frames caught | Phone | Looking away | Yawning | "Watching" |
|---|---|---|---|---|---|---|---|---|
| 0.60 | 2,812 | 0.97 | 81 | 88% | 100% | 89% | 73% | 10% |
| 0.70 | 2,452 | 1.00 | none | 79% | 100% | 77% | 56% | 28% |
| 0.80 | 1,910 | 1.00 | none | 62% | 97% | 51% | 29% | 45% |
| 0.90 | 1,397 | 1.00 | none | 45% | 94% | 23% | 10% | 61% |
| 0.95 | 1,016 | 1.00 | none | 33% | 85% | 5% | 1% | 76% |

0.80 was fixed before these clips were scored. 0.70 looks better here, but this table is the test set, so I checked
0.70 where it was not chosen: the other model, on car 2 and six vlog drivers it never saw (7,900 scored frames,
3,803 of them attentive), raised 235 alerts, all on distracted frames, and none on an attentive frame. That shows the alerts stay
correct at 0.70, not that the 79% carries over, so the demo and every headline figure here stay at 0.80.

**A third car in training (notebook version 22).** I added FORM, 1,560 phone photos of at least 15 people in one more
car, mostly at night. First the test: the v20 model above had never seen it, and on its pictures (one at a time, no
smoothing, threshold 0.8) it raised 236 alerts, all on distracted pictures and none on the 390 attentive ones, but
caught only 20% of the distraction. On 606 frames of four more unseen drivers by day (DrivFace) it raised none.

Then the retrain, same recipe, with every car held out in its own fold (per frame, no smoothing):

| Car held out | Frames | Accuracy | Alerts at 0.8 | Alert precision | Distracted frames caught |
|---|---|---|---|---|---|
| Car 1 | 26,374 | 84.2% | 15,601 | 0.997 | 78% |
| Car 2 | 1,759 | 67.7% | 586 | 0.995 | 44% |
| Car 3 (FORM) | 1,560 | 51.1% | 377 | 0.987 | 32% |

All held-out groups together: 78.1% over 82 groups. The model built from this run without car 1 (v22), through the
app on the same four car 1 clips and at the same 0.8:

| | v20 | v22 (third car added) |
|---|---|---|
| Alerts | 1,910 | 2,309 |
| Alert precision | 1.00 | 1.00 |
| Alerts on the 1,072 attentive frames | none | none |
| Distracted frames caught | 62% | 75% |
| Phone / looking away / yawning, shown as a distraction | 97% / 51% / 29% | 99% / 90% / 24% |

One more car in training moved looking away from 51% to 90% on a car neither model saw. (v22 also carries the
trainer's small label fixes, so the gain is not from the new car alone, and this is one test car.) Yawning did not
improve (FORM has none), and eating and grooming are untouched.

**Which model the demo and the film show: v20.** v22 catches more, but in its yawning clip the label reads "Looking
away" on the yawning driver for two short stretches (an alert, with the wrong name). v20 never shows a wrong name in
the 20 seconds shown, so it stays on screen until v22 does the same. Over the whole yawning clip both models do it:
v20 on 31 of its 252 alert frames, v22 on 76 of 208. Holding a name for half a second before it may change (a rule
fixed before these clips were scored; `name_hold`, off by default) did not help: the model reads those stretches as
looking away for seconds at a time, so this needs more yawning footage, not smoothing.

**More people and two image models (v27two).** I added 205 more Creative Commons driving vlogs from 196 new channels
(labelled by hand), the NITYMED night-time yawning set (126 videos, 21 drivers, held out as one group because its
files do not say who is who), and joined CLIP ViT-L/14 to CLIP ViT-B/16 (both frozen). Per frame, every group held
out in turn:

| Held out | v22 (CLIP-B) | v27two (CLIP-B + CLIP-L, all new data) |
|---|---|---|
| Car 1 | 84.2% | 84.4% |
| Car 2 | 67.7% | 85.3% |
| Car 3 (FORM) | 51.1% | 52.9% |
| Simulator | 57.7% | 64.0% |
| Vlog drivers in the earlier set: eating recall / precision | 0.05 / 0.69 | 0.34 / 0.49 |
| Vlog drivers in the earlier set: grooming | 0.11 / 0.55 | 0.29 / 0.88 |
| All earlier groups | 78.1% | 80.3% |

Through the app on the four car 1 clips (car 1 unseen), threshold 0.8: 2,052 alerts, all on frames the dataset labels
as distracted, none on the 1,072
attentive frames, 66% of distracted frames caught (v20 62%, v22 75%); phone 100%, looking away 74%, yawning 14%. A
wrong distraction name appears on 2 alert frames (v20 31, v22 88). Against the frame-exact yawn key, v27two shows a real yawn as a
distraction on 85 yawning frames (13% of all 644, 17% of the 487 in real video; v20 28% and 38%), and 36 of its 121
yawn-clip alert frames are in the second after a yawn ended. Counted as whole yawns in real video, v27two alerts on 7
of 15 and v20 on 13 of 15. Its yawning is the one place it is clearly behind v20. It runs at about 19 frames a second on the graphics
card. A model that never saw NITYMED finds its night yawns only 1% of the time, so yawning on a new kind of footage
still needs that kind of footage in training.

**Whole behaviours, not only frames.** A yawn or a phone call lasts several seconds, so the question that matters
is whether the app raises an alert during it, and how soon. Counted in real video only (the car 1 yawning clip ends
with 21 s of single pictures from many recordings, which no model alerts on), with an alert counting if it comes
during the behaviour or within a second after it:

| | v20 (in the film) | v27two | v28two (two backbones, every new vlog) |
|---|---|---|---|
| Car 1 yawns alerted (frame-exact key) | 13 of 15, median 0.0 s | 7 of 15, median 1.2 s | 7 of 15, median 1.5 s |
| Car 1 phone episodes alerted | 7 of 7 | 7 of 7 | 7 of 7 |
| Car 1 looking-away episodes alerted (share of each under an alert) | 9 of 9 (62%) | 9 of 9 (90%) | 9 of 9 (86%) |
| First alert after a clip starts (phone, looking away) | 1.4 s, 0.5 s | 0.5 s, 0.5 s | 0.5 s, 0.5 s |
| Eating on six unseen vlog drivers (events alerted) | 0 of 5 | 3 of 5, median 1.5 s | 3 of 5, median 0.0 s |
| Grooming on six unseen vlog drivers | 2 of 3, median 12 s | 2 of 3, median 3.6 s | 1 of 3, median 3.1 s |
| Wrong distraction name, car 1 clips (frames) | 31 | 2 | 0 |

A delay of 0.0 s means the alert was already up when the behaviour began. The 0.5 s is the app's minimum hold before
it changes what it shows. Phone and looking away are caught as whole behaviours every time by all three models;
yawning is where the newer models fall behind v20. On the vlog clips the newer models raise alerts on some frames the
key calls attentive; checked by eye, those frames show the driver holding a burger and fries, or turned to a
passenger behind him, so the key is wrong or unclear there rather than the model.

### 5. A correction: mirrored pictures

The Ala Mahlak set stores about every other picture mirrored left to right. My first app test built clips by joining
the pictures in number order, so the driver flipped sides ten times a second, and I did not notice. The flip showed
up when someone read the published film clips frame by frame. I checked it by pixels on the dataset: in all four
car 1 folders, every consecutive pair is closer when one picture is flipped, and the orientation follows the file
number (even is true, odd is mirrored). Car 2 is the same except its yawning folder.

I withdrew every app-level number from those clips and measured again on true-orientation pictures only; section 4
shows the new figures. At threshold 0.8 the overall result held: every alert fell on a frame the dataset labels as
distracted, and the share of distracted
frames caught did not change. Looking away is now caught less often than the mirrored clips suggested; phone,
yawning and attentive moved by a few points. The other app tests are re-run as well: the threshold table is in
section 4, the second car under Limits and the two-backbone model in section 3.
The cross-validation figures in sections 2 and 3 stand: the mirrors never cross between training and
test. The demo media at the top come from the new true-orientation clips.

### 6. Speed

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
uv run python -m ddd --source path/to/clip.mp4 --model models/standin_random --out sessions
```

Add `--loop` to play the clip over and over; `ddd.measure` scores only the first pass of a looped session.

**On a photo** (any image file OpenCV reads): the same command. A photo has no time axis, so the app feeds it until the
smoother's hold has run (`min_hold` + `name_hold` plus one frame: 17 frames at 30 fps, the model runs once) and then shows its
decision, as `--loop` would. `ddd.batch` records those frames; `ddd.measure` scores the last one.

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

The renderer needs Google Chrome (or Chromium) and ffmpeg. It finds Chrome on the PATH or at the usual macOS and
Windows install places; set `DDD_CHROME` to point it elsewhere. Sessions are written to `./sessions` unless `DDD_OUT` or `--out` says otherwise.

**Measure** recorded sessions against hand labels:

```bash
uv run python -m ddd.measure --labels labels.json --sessions sessions --out report
```

The labels file is `{"clips": [{"file": "<video file name>", "segments": [{"start_s", "end_s", "class"}]}]}`, where
`class` is one of the model's class ids (for example `"phone"`). It writes `measure.md` and `measure.json`: per class
recall and precision for the raw top-1 and for the shown state, "Not sure" counted separately, alert precision and
recall in alert mode, and confusion matrices. A class with no footage says "no footage", never 0.

Without `--out`, sessions go to `./sessions` (or the folder named by `DDD_OUT`).

**FUSE: a second, temporal opinion (optional, off by default).** FUSE adds a second way to alert, and never removes one:

- **The rule.** Alert when the app alerts OR when a small temporal student is confident the driver is distracted. The
  student reads 2 s of the driver around each moment, a strip of 9 frames 0.25 s apart, and is confident when its
  distracted share s >= tau.
- **The cost of the look-ahead.** Its decisions come 1 s after the moment, because the strip needs the next second. The
  app's own alerts are not delayed.
- **Turning it on.** Install the extra (`uv sync --extra fuse`: onnx and MediaPipe) and add a `fuse` block to a two-tower
  model's JSON. `docs/fuse-model.example.json` shows one. The usual commands then run with it, and every frame in
  `frames.jsonl` gets a `fuse` record with each 0.25 s decision. The page then shows FUSE's alert, tagged "app",
  "temporal" or "yawn" by where it came from.
- **What it needs.** The student fold models, a CLIP face tower, and two face models that we do not ship: YuNet (OpenCV Zoo,
  MIT) and the MediaPipe Face Landmarker (Apache 2.0). [docs/FUSE-SHIP.md](docs/FUSE-SHIP.md) says where to get each file,
  how the strip and the tokens are made, and what FUSE costs on CPU and GPU.

FUSE_V, a variant with a vision-language verifier, is experimental and off.

## Train it

`training/ddtrain.py` is one file that prepares the data, trains, scores every fold and exports ONNX. It runs on a
Kaggle GPU notebook; `training/make_notebook.py` wraps it:

```bash
python training/make_notebook.py heed.ipynb --data=heed --probe clip --l2 0.01 --alert 0.8
```

Upload the notebook, attach the datasets and turn on a GPU. With `--data=heed` (or `--data heed`) it reads three
attached sources: the vlog frames (a `labels.csv` beside the frames), the Ala Mahlak set and the Driver Activity
Dataset. If a `FORM` folder is found (attached, or unzipped under `/kaggle/temp`), it is added as a third car. Without `--data` it reads the competition photos.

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
| [Ala Mahlak Driver Monitoring Dataset](https://www.kaggle.com/datasets/abdoreldeeb/driver-monitoring-system-dataset) (abdoreldeeb, Kaggle) | Real cars, camera on the dash facing the driver, two cars, parked. Safe 6,858, phone to ear 7,316, looking away 7,030, yawning 6,929. About every other picture is stored mirrored left to right | CC BY 4.0 | Training and the unseen-car tests (app tests on true-orientation pictures only); the demo media here |
| [Driver Activity Dataset](https://www.kaggle.com/datasets/guanhualee/driver-activity-dataset) (guanhualee, Kaggle) | A driving-simulator rig, 15 people; camera o02, the front view | CC BY-SA 4.0 | Training, reported separately as "simulator" |
| [FORM: A Dataset for Driver Monitoring System](https://zenodo.org/records/6695771) (Zenodo) | Phone photos from the dash of one car, at least 15 people, mostly at night. Forward 390, looking away 390, phone 780 | CC BY 4.0 | Training from notebook version 22, as a third car |
| [DrivFace](https://archive.ics.uci.edu/dataset/378/drivface) (UCI) | 606 frames of 4 drivers in a moving car | CC BY 4.0 | Testing only |
| Creative Commons driving vlogs from YouTube | 73 vlogs, 64 drivers, labelled by hand; 205 more from 196 new channels added for v27two | CC BY | Training; frames kept privately, never published |
| [NITYMED](https://datasets.esdalab.ece.uop.gr/) (University of the Peloponnese) | 126 night-time videos, 21 drivers yawning and nodding, dash camera | Creative Commons Attribution; cite the papers; "Videos can be used for research" | Training and testing for v27two only; no frame of it is shown here |
| State Farm Distracted Driver Detection (Kaggle competition) | Competition photos, 26 drivers | Competition rules | Building and checking the trainer only. Not in Heed's model, not in this repo |

Left out after looking at the images: "Multi-Class Driver Behavior" and "Revitsone 5-class" (they are the competition
photos under other names), and several sets that mix in copies of other datasets or fleet footage of identifiable
drivers. After that, the two Ala cars and the simulator set were the only clean open in-cabin sources I found. The
larger multi-car sets are released for research use under agreements I have not signed.

## Limits

- **Eating and grooming on unseen drivers do not work yet.** On vlog drivers left out of training (notebook version
  15): eating or drinking recall 0.04 / precision 0.31 (338 frames), grooming 0.07 / 0.31 (297 frames), phone in the
  vlogs 0.09 / 0.09 (90 frames).
- **Weak on the second car and on vlog drivers in the app.** Model trained without car 2 and six vlog drivers, run
  on true-orientation car 2 pictures and seven one-minute clips of those drivers, threshold 0.8. The vlog clips carry a
  hand label every 5 or 10 seconds, corrected by the blind second look; only the frames around a label are scored
  (7,900 frames). 177 alerts, all on distracted frames, none on 3,803 attentive frames, but only 4% of the 4,097
  distracted frames raised an alert. Phone on car 2 was shown 63% of the time and never wrongly. Looking away on
  car 2, and eating and grooming on the vlog drivers, never raised an alert: almost all were shown as attentive.
- **Balancing the classes does not fix it.** On the bench, a class-balanced head lifts eating recall on unseen vlog
  drivers from 0.05 to 0.37, but two of three eating calls are then wrong, and alert precision on car 1 falls from
  1.00 to 0.80. Only 24 vlog drivers are seen eating and 17 grooming; the model needs more drivers, not another head.
- **Vlog alerts are rare and not proven reliable.** Per frame over all 64 held-out vlog drivers, the shipped recipe
  raises 18 alerts at 0.8 and 6 are wrong. In the app test above no alert came from a vlog clip at all.
- **The small car's score is unstable.** Car 2 held out moved from 48.8% (version 13) to 73.7% (version 15) with the
  same model family and different fold partners and labels.
- **The real-car skill comes from the other car.** When both cars were held out together, accuracy on them was 25.4%.
  Two cars is not many.
- **The simulator is hard for it:** 56.0% held out.
- **One unseen car in the app test.** The car 1 results come from one car in one direction, on 4,164 frames.
- **Half the real-car pictures are mirrored copies.** The Ala Mahlak set stores about every other picture flipped
  left to right (section 5). Training and cross-validation use both; the app test uses true-orientation pictures only.
- **Labels are approximate.** Vlog labels come from small contact-sheet frames. A blind second look at 1,615 of them
  agreed with the first label on 49.2%. The corrections are applied from notebook version 15 on.
- **Not tested with a live camera.** Camera input is implemented but I have only run recorded video.

## Credits

- **Demo footage** in `docs/media/` (`heed-hero.gif`, `heed-away.png`, `heed-yawn.png`, `heed-attentive.png`):
  [Ala Mahlak Driver Monitoring Dataset](https://www.kaggle.com/datasets/abdoreldeeb/driver-monitoring-system-dataset)
  by abdoreldeeb on Kaggle, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: frames shown
  inside Heed's interface with the model's output drawn around them, scaled down, and cut to a short loop.
- **Training data:** the Ala Mahlak set (CC BY 4.0), FORM (Zenodo record 6695771, CC BY 4.0), the Driver Activity Dataset by guanhualee
  ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), and the creators of 73 Creative Commons driving vlogs.
- **NITYMED** is cited as its authors ask: N. Petrellis et al., "Challenges Towards Hardware Acceleration of the
  Deformable Shape Tracking Application", IEEE VLSI-SoC 2021; "Software Acceleration of the Deformable Shape Tracking
  Application", ACM SPRA 2021; "High Speed Implementation of the Deformable Shape Tracking Face Alignment Algorithm",
  Euromicro DSD 2021, pp. 174-177.
- **Backbones:** CLIP by OpenAI and DINOv2 by Meta, loaded through [timm](https://github.com/huggingface/pytorch-image-models).
- **Software:** ONNX Runtime, FastAPI, Uvicorn, OpenCV, NumPy, Pillow, PyTorch, ffmpeg, Chrome.

## Licence

The code (`ddd/`, `training/`, `tools/`, `tests/`) and the charts and diagrams in `docs/media/` (the `.svg` files) are
under the [MIT licence](LICENSE).

MIT does not cover the rest:
- **Demo footage** in `docs/media/` (the GIF and the stills) shows frames from the Ala Mahlak Driver Monitoring
  Dataset and stays under its [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence, with the credit above.
- **Datasets** are not in this repository. Each keeps its own licence and terms (see [Data and licences](#data-and-licences));
  getting them is up to you, under those terms.
- **Trained models (weights)** are not in this repository and are not licensed.
- **The Heed name and logo** in `brand/` are not licensed for reuse.
