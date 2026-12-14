"""Shared helpers for the drive replay scripts."""
import json, numpy as np
from datetime import datetime
from pathlib import Path
from PIL import Image

import os
# The full NVIDIA checkpoint (with the action expert): a local folder, or the Hugging Face id.
CKPT = os.environ.get("ALPAMAYO_CKPT", "nvidia/Alpamayo2-Edge")

def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()

def load_log(drive):
    entries = [json.loads(l) for l in (Path(drive) / "log.jsonl").read_text().splitlines() if l.strip()]
    v0 = ts([e for e in entries if e["kind"] == "video"][-1]["time"])
    for e in entries:
        e["t"] = ts(e["time"]) - v0
    return entries

def history(speed, mode="speed"):
    v = 0.0 if mode == "zero" else float(speed or 0.0)
    xyz = np.zeros((1, 1, 20, 3), np.float32)
    xyz[0, 0, :, 0] = -v * 0.1 * np.arange(19, -1, -1)
    rot = np.broadcast_to(np.eye(3, dtype=np.float32), (1, 1, 20, 3, 3)).copy()
    return xyz, rot

def frames_at(frames, t):
    # four upright frames at t-1.5, -1.0, -0.5, 0 s (frames sampled at 2 fps)
    idx = [min(max(int(round((t - d) * 2)), 0), len(frames) - 1) for d in (1.5, 1.0, 0.5, 0.0)]
    imgs = [np.asarray(Image.open(frames[i]).convert("RGB")).transpose(2, 0, 1) for i in idx]
    return idx, np.stack(imgs)

def sample(imgs, t, speed, hist_mode="speed"):
    xyz, rot = history(speed, hist_mode)
    tsu = np.array([int((t - d) * 1e6) for d in (1.5, 1.0, 0.5, 0.0)], np.int64)
    return {"image_frames": imgs, "camera_indices": np.ones(4, np.int64),
            "absolute_timestamps": tsu, "ego_history_xyz": xyz, "ego_history_rot": rot}
