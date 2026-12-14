# Drive mode

How Drive mode works, how its heads-ups were tuned, and how they got faster. Back to the [README](../README.md).

## What to expect from the answers

NVIDIA documents scene Q&A with six cameras and four frames per camera. A single phone
photo, labeled as the front camera, is a smaller input than the model was tuned on, so
answers can be thinner or wrong. The Swift API accepts up to eight images and treats them
as consecutive front-camera frames, half a second apart.

The app's **Live camera** mode keeps one back-camera frame every 0.5 s and sends the newest
four (adjustable from one to four) with each question, matching NVIDIA's four frames per
camera. It can also ask again a few seconds after each answer. **Photo** mode sends one
image.

## Drive mode (experimental)

**Drive** speaks turn-by-turn directions and, every few seconds, a short heads-up about
what the camera sees ("Heads up: cyclist on the right shoulder"). It is advisory and
voice-only: the driver stays in control, and it is not a driver assistance or safety system.

- **Directions** come from Apple Maps routing (MapKit and Core Location), spoken at about
  800 m, 300 m and at the turn, with rerouting when you leave the route. They do not use
  the model and work without it.
- **Heads-ups** show the model the newest camera frames plus the upcoming maneuver as text,
  and ask for the one thing most worth noticing. A heads-up is spoken only if it is ready
  within 6 s of the frame, says something, passes the yes/no check (below), is not a repeat
  of the last 30 s, and is not a command. The model is never allowed to say when to turn, stop or go; those sentences are
  dropped. Heads-ups hold off near a maneuver and pause when the phone gets hot.
- **Simulate drive** moves along the route at about 47 km/h without GPS, for trying it at
  a desk with the camera pointed at a screen playing dashcam video.

- **Drive log.** Every drive is saved to `Documents/DriveLogs/<start time>/`: `log.jsonl`
  has one line per look (time, position, speed, the next turn the model was told, its
  answer word for word, and whether it was spoken or why not: nothing to report, too late,
  repeat, blocked as a command, held for directions), plus each spoken direction. The newest
  frame of each look is in `frames/`. Open it in the app under **Past drives**, or copy the
  folder off the phone with Finder or the Files app. An hour of driving is roughly 50 MB.
- **Drive video.** Unless turned off, each drive is also recorded as `drive.mov` (1080p
  HEVC, no audio, about 40 MB a minute) from the same camera stream, and lined up with the
  log: in **Past drives**, tap a look to jump to the moment the model saw it.

- **Shadow driver (advice only).** Alongside the heads-ups, the model reasons as if it were
  driving, using its native driving prompt: the four newest frames, 2 s of ego history and the
  navigation instruction counted down from the live distance ("Turn left in 120m"), with the
  task "output the chain-of-thought reasoning of the driving process, then output the future
  trajectory". It looks each time a direction is spoken and every 8 s otherwise, and it
  takes turns with the heads-up look on the one engine. The Drive screen shows a panel,
  **Shadow driver (advice only)**, with "Model would: ..." and its age in seconds, greyed out
  after 6 s. It is **never spoken**. Each look is logged with `kind: "shadow"`, with
  its frame, the direction on screen (`direction`), what the model was told (`route`) and its
  reasoning (`text`). A text-only check against the direction is logged too (`sync`,
  `ignoresDirection`): for example, the direction says turn left soon and the reasoning
  says turn right or go straight. "<NOMINAL>" means the model saw nothing that needed
  reasoning, and is shown as "Carry on as normal". Turn it off in Drive settings.
  The phone gets reasoning only. The action expert that turns it into a path is not in the
  converted checkpoint, so the phone has no trajectory.
- **GPS track.** Each drive also writes `track.jsonl`: one line a second with time,
  position, speed, course and accuracy. The Shadow driver builds its ego history from it
  (a constant-speed arc with the recent course change), and it is the ground truth for
  scoring the model against what the driver did.

### Heads-up check and model settings

Tuned on replays of the 2026-12-11 15:38 and 15:42 drives with the phone's own q4
checkpoint on the Mac (`tools/drive-replay/`, hand labels in `labels_2026-12-11.json`).
The numbers are from 2 drives, about 18 labelled events: treat them as a direction, not
a measurement to two decimals.

**The yes/no check.** Before a heads-up is spoken, the app names its category (cyclist,
bus, person, road works, animal, vehicle) and asks the model "Is there a cyclist in front
of the car right now? Answer yes or no." about the look's own two full frames, which the
model has already read (see "Speed"). It reads P("yes") from the first answer token: only
the question is read, no decoding. Below 0.15 the heads-up is logged as "Unconfirmed, not spoken". A
heads-up that names no road user or road works is not spoken either.

Precision and recall of spoken heads-ups against the labels (looks every 2.5 s, look on 2
full frames unless noted, check on 2 small frames unless noted):

| Filter | Spoken | Correct | Precision | Recall | Extra delay |
|---|---|---|---|---|---|
| none (4 frames, the old default) | 41 | 11 | 0.27 | 0.39 | |
| none | 29 | 8 | 0.28 | 0.39 | |
| sentence confidence > -0.5 (mean token log prob, 4 frames) | | | 0.38 | 0.28 | |
| same category two looks in a row (4 frames) | | | 0.30 | 0.22 | +1.9 s (+5 s at 5 s cadence) |
| two in a row and check 0.2 (4 frames, check on 4 frames) | | | 0.86 | 0.22 | |
| check ≥ 0.1 | 14 | 8 | 0.57 | 0.39 | +0 s |
| check ≥ 0.15 | 10 | 7 | 0.70 | 0.33 | +1.3 s compute |
| **check ≥ 0.15 on the look's 2 full frames (in use)** | 9 | 8 | **0.89** | **0.39** | question only |
| same, 8-bit vision tower | 9 | 8 | 0.89 | 0.39 | |
| same, vision tower on the Neural Engine | 11 | 9 | 0.82 | 0.39 | |
| check ≥ 0.2 | 8 | 6 | 0.75 | 0.28 | |
| check ≥ 0.2, check on 4 full frames | 9 | 8 | 0.89 | 0.39 | +3.9 s compute, too slow |
| 4-frame look, check ≥ 0.15 on 2 small | 11 | 9 | 0.82 | 0.28 | look 1.4 s slower |

The check separates true from false heads-ups far better than token confidence (AUC 0.97
against 0.74 to 0.84). Two-in-a-row costs a look interval of delay and most of the
recall. The check drops the known false ones: "A cyclist" at 2:20 (P(yes) 0.08) and "An
oncoming car" at 1:40 (0.06) on 15:38, and the repeated "cyclist crossing" around 1:50 on
15:42 (0.02 to 0.04). The 2-frame look no longer says "school bus stop" at 1:45 on 15:42:
it says "An oncoming car", which is right there. The best pair (check on 4 full
frames) is too slow: a look plus its check must finish within the 6 s freshness limit.

**Frames and image size.** Warm runs on an iPhone 16 Pro Max (prefill about 4 ms a
token, decode about 47 tokens/s), with the matching replay quality:

| Look | Prompt tokens | Total on the phone | Precision / recall (no check) |
|---|---|---|---|
| 4 frames, full (320x576) | 869 | 3.9 s | 0.27 / 0.39 |
| 3 frames, full | 679 | 3.1 s | 0.26 / 0.33 |
| **2 frames, full (heads-ups)** | 489 | **2.5 s** | 0.28 / 0.39 |
| 4 frames, small (256x480) | | 2.7 s | 0.21 / 0.33 |
| 2 frames, small | 369 | 1.6 s | 0.24 / 0.28 |
| 2 frames, smaller (224x416) | | 1.5 s | 0.26 / 0.11 |
| 2 frames, tiny (192x320) | 249 | 1.0 s | 0.27 / 0.33 |
| 1 frame, full | | 1.7 s | |
| Shadow driver, 4 frames, full | 887 | 4.0 s | |
| Shadow driver, 2 frames, smaller | | 1.9 s | |

Heads-ups use 2 full frames. Smaller images save time but lose recall or, with the
check, precision (tiny: 0.55 at 0.15). The Shadow driver keeps 4 full frames (its prompt
was trained on 4). Live camera keeps its own frame setting. How the looks are made faster
without changing their answers is under "Speed".

### Fine-tuned heads-ups

`tools/drive-replay/finetune_headsup.py` trains a small LoRA adapter (rank 8 on the attention
projections, 13 MB) on recorded drives. Its targets are self-distilled: the yes/no check
decides what each look should have said, so no hand labels are needed. Trained on the three
13 Dec drives and scored on the hand-labelled 11 Dec drives, the fine-tuned look alone gave
precision 0.75 and recall 0.50, against 0.89 and 0.39 for the original look with the check.

The app runs the adapter next to the 4-bit weights (merging it into the 4-bit weights lost
too much: 0.67 / 0.50). Copy `convert/adapters/headsup-2026-12-13.safetensors` and its
`.json` to `Documents/Model/headsup-adapter.safetensors` (and `.json`); Settings >
"Fine-tuned heads-ups" turns it on or off. It covers the heads-up look only, not the Shadow
driver or Photo mode, and adds no time once warm (1.53 s against 1.52 s on the phone).
### Speed

Almost all of a look is reading the prompt (about 4 ms a token on the phone); writing the
answer is about 0.3 s. Drive mode cuts the reading in three ways:

- **The check reuses the look.** A prompt is the system prompt, the frames, then the
  question, and everything up to the end of the frames does not depend on the question.
  `AlpamayoScene` keeps the model's key-value cache at that point, so the look, its yes/no
  check and the Shadow driver's look and check each read only their own question. The
  answers equal the whole-prompt ones token for token (checked on the Mac). The check now
  runs on the look's own frames at full size, which also scored better on the replays than
  the old 2-small check: precision 0.89 against 0.70, recall 0.39 against 0.33 (threshold
  0.15, looks every 2.5 s). On the Mac the check takes about 0.04 s instead of 0.5 s.
- **The older frames are read first.** A look starts on the frames the camera already
  holds and then waits for the next one (0.5 s later), so once the newest frame is taken
  only that frame, the question and the answer remain. The frames stay 0.5 s apart.
- **Vision on the Neural Engine (on by default).** With `vision.mlmodelc` (or
  `vision.mlpackage`) in the model folder, the vision tower runs through Core ML on the
  Neural Engine, leaving the GPU to the language model, and the MLX vision weights are
  dropped from memory (they are read back if an image of another size, such as a 4:3
  photo, needs the MLX path). Settings > Speed > "Vision on Neural Engine" turns it off.
  The Neural Engine computes in float16: its features differ from MLX's by about 6%
  against 3% between bfloat16 and float32, and on the replays heads-ups scored 0.82 / 0.39
  against 0.89 / 0.39 (111 of 127 answers identical).

On an iPhone 16 Pro Max (warm, `-autoBenchmark`, `scene-mlx` and `scene-ane` rows), a
heads-up used to take 2.0 s for the look plus 1.3 s for the check. Now:

| | Older frame (while waiting) | Newest frame | Answer | Check | After the newest frame |
|---|---|---|---|---|---|
| Vision on the GPU | 0.89 s | 0.85 s | 0.33 s | 0.12 s | 1.30 s |
| Vision on the Neural Engine | 0.60 s | 0.56 s | 0.32 s | 0.12 s | 1.00 s |

To put the Core ML model on the phone, compile it on the Mac and copy the folder into
`Documents/Model` next to the checkpoint:

```bash
xcrun coremlcompiler compile convert/Alpamayo2-Edge-QA-MLX-q4/vision.mlpackage /tmp/mlc
```

**Shadow driver: unsure.** Its reasoning is shown, greyed, with an orange "unsure" label
when the first sentence's mean token log probability is below -0.8, or when it claims a
traffic light or road user that the yes/no check (threshold 0.2) does not confirm. On the
replays it said "The traffic light has turned green" with high confidence while the phone
filmed the dashboard, so confidence alone does not catch stock phrases. The traffic-light
threshold is not tuned on labels yet.

Each look's confidence, check category, P(yes), confirmation and frame setting are logged
(`confidence`, `category`, `checkYes`, `confirmation`, `unsure`, `setting`) and shown in
**Past drives**.

**Switching Photo, Live camera and Drive** used to freeze the screen for about 9 s
between Live and Drive: each screen attached its own camera preview layer to the running
session. There is now one preview, moved between screens, the camera keeps running between
Live and Drive (it stops 3 s after switching to Photo), and the voice list loads off the
main thread. Measured with `-autoSwitchBenchmark` (12 switches, longest gap between
frames): median 445 ms and worst 9.2 s before, median 45 ms and worst 103 ms after.

Launch arguments for measuring on the phone: `-autoBenchmark` (times the drive settings and
the check, writes `Documents/benchmark-result.txt`, frames from `Documents/benchmark.jpg`)
and `-autoSwitchBenchmark` (writes `Documents/switch-result.txt`).

Mount the phone facing forward, set the destination before moving, and keep the app in the
foreground (the camera stops when the phone locks). Drive mode does not plan or steer.

### Replaying a drive with the planned path (Mac)

The full NVIDIA checkpoint still has the action expert. On a Mac,
[SMJD11/mlx-vla](https://github.com/SMJD11/mlx-vla) loads it from NVIDIA's own weights and
returns the reasoning plus a 64-waypoint planned path, in about 1.3 s per look on an M2 Max.
`tools/drive-replay/` replays a drive copied off the phone, and renders overlay videos with
the reasoning, the planned path (an approximate projection), a steering-wheel angle and a
direction-sync badge. It can also render the Shadow driver looks the phone logged. See
[tools/drive-replay/README.md](../tools/drive-replay/README.md).

A checkpoint converted before the four-frame self-test existed can get it without
reconverting: `python convert/update_selftest.py <checkpoint folder>`.
