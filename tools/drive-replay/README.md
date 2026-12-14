# Drive replay on the Mac

These scripts replay a drive recorded by the app's Drive mode with Alpamayo 2 Edge's
native driving prompt, the one NVIDIA's trajectory inference uses. Unlike the phone, the
Mac runs the full checkpoint, action expert included. Each look gives:

- the chain-of-causation reasoning ("Decelerate and turn left at the intersection to
  follow our route.", or `<NOMINAL>` when nothing needs reasoning)
- the 64-waypoint planned path (6.4 s at 0.1 s)

The output is advice for review only. It is not a driving instruction.

## Setup

```bash
python3.12 -m venv .venv-replay
.venv-replay/bin/pip install "git+https://github.com/SMJD11/mlx-vla.git"
```

The model is `nvidia/Alpamayo2-Edge` (about 5 GB, downloaded on first use). To use a
local copy, set `ALPAMAYO_CKPT=/path/to/snapshot`. You also need `ffmpeg` on the PATH.

## Replay a drive

Copy a drive folder off the phone (Files app: On My iPhone > Alpamayo QA > DriveLogs).
The folder needs `log.jsonl` and `drive.mov`.

```bash
.venv-replay/bin/python tools/drive-replay/run_shadow.py <drive folder> <drive folder>/shadow.json
```

- Looks run every 1 s and at each spoken direction.
- The model gets 4 upright frames (t-1.5 s to t) and the navigation instruction counted down
  from the latest direction ("In 300 meters, turn left" becomes "Turn left in 280m"). It
  also gets an ego history of 20 poses at 0.1 s, built from the log's speed as a straight
  line. Drives logged with `track.jsonl` have better speed data, but the scripts do not
  use it yet.
- A look whose reasoning starts with a garbled `<NOMINAL>` ("<N1000, as ...") is run again
  with that first token blocked, to get the real sentence. The row is marked `forced`.
- At the end it compares three ego histories at the turn moments: none, standing still,
  and from speed.
- Rows are saved to `shadow.rows.jsonl` as they come, so an interrupted run picks up where
  it stopped.

## Render videos

```bash
python tools/drive-replay/render.py <drive>/drive.mov <drive>/shadow.json out-path.mp4 path
python tools/drive-replay/render.py <drive>/drive.mov <drive>/shadow.json out-shadow.mp4 shadow
python tools/drive-replay/render.py <drive>/drive.mov <drive>/log.jsonl out-phone.mp4 log
```

- **path**: every look's planned path is drawn on the frame, with the steering-wheel angle
  (from the path's curvature, 15:1 steering ratio), slowing or speeding up, and a sync
  badge (`intent.py`). The badge compares the path with the direction: it is green when
  they agree, and red when the direction says turn left but the path goes straight, turns
  the other way, or turns early. The projection is **approximate**: it assumes the phone is
  1.2 m high, 1.5 m ahead of the rear axle, pitched 5° down, with a 65° horizontal field
  of view.
- **shadow**: reasoning only, every 5 s and at each direction.
- **log**: what the phone's Shadow driver logged (`kind: "shadow"`), with its text-only
  sync check. No path.

For a phone-sized copy:

```bash
ffmpeg -i out.mp4 -vf scale=960:540 -c:v libx264 -crf 30 out-phone.mp4
```

## Heads-up tuning (phone checkpoint)

These run the phone's own q4 checkpoint (`convert/Alpamayo2-Edge-QA-MLX-q4`, or
`$ALPAMAYO_QA_MODEL`) with the converter's environment (`convert/.venv`), so the answers
match the app's. They need a drive's `log.jsonl` and either `drive.mov` or a folder of
upright frames at 2 fps (`--frames`). A config `NxS` is N frames (newest, 0.5 s apart) at
size S: 0 full (320x576), 1 small (256x480), 2 smaller (224x416), 3 tiny (192x320).

```bash
source convert/.venv/bin/activate
# heads-up looks every 2.5 s, per config, with per-token log probabilities
python tools/drive-replay/headsup_sweep.py <drive> sweep.jsonl --configs 4x0,2x0,2x1 --shadow 4x0
# the yes/no check: P(yes) per category per look time
python tools/drive-replay/verify_probe.py <drive> verify.jsonl --configs 2x1
# precision, recall and extra delay against hand labels, for each filter
python tools/drive-replay/eval_headsup.py tools/drive-replay/labels_2026-12-11.json \
    <drive name>=sweep.jsonl --config 2x0 --verify-config 2x1 --checks 0.1,0.15,0.2 \
    --verify <drive name>=verify.jsonl
```

`--verify` takes several values, so put it last. `--dump` prints every look with its
verdict, category, P(yes), confidence and label.

`labels_2026-12-11.json` holds, per drive, the time ranges where each category was really
in front of the car, plus overrides for answers that are known false. A spoken heads-up
counts as correct when its category is labelled at that time; an event counts as found
when a correct heads-up is spoken during it.

## Files

- `run_shadow.py`: the replay.
- `shadow_lib.py`: log reading, frame selection and ego history.
- `intent.py`: steering, speed intent and the sync check, from a planned path.
- `render.py`: the overlay videos.
- `headsup_sweep.py`: heads-up (and Shadow driver) looks with the phone's checkpoint per
  frame count and image size, with per-token log probabilities.
- `verify_probe.py`: the yes/no check per category.
- `eval_headsup.py`: scores the filters (confidence, two in a row, the check) against
  labels.
- `headsup_filters.py`: Python copies of the app's verdict and category rules.
- `headsup_lib.py`: the app's question and log helpers.
- `labels_2026-12-11.json`: hand labels for the 15:38 and 15:42 drives.
