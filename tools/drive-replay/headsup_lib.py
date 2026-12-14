"""Drive log helpers for the heads-up replay and evaluation scripts."""
import json, re
from datetime import datetime
from pathlib import Path

import numpy as np

# DriveAdvisor.question(route:) without the "Navigation: ..." line. Keep in step with Swift.
QUESTION_TAIL = (
    "In one short sentence of at most 12 words, name the single most important thing "
    "the driver should notice right now, such as a person crossing, a cyclist, an "
    "oncoming car, a stopped vehicle or road works. Describe it; do not tell the "
    "driver when to turn, stop or go.")


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def load_log(drive):
    entries = [json.loads(l) for l in (Path(drive) / "log.jsonl").read_text().splitlines() if l.strip()]
    v0 = ts([e for e in entries if e["kind"] == "video"][-1]["time"])
    for e in entries:
        e["t"] = ts(e["time"]) - v0
    return entries


def speed_at(entries, t):
    pts = sorted((e["t"], e["speed"]) for e in entries if e.get("speed") is not None)
    if not pts:
        return 0.0
    xs, vs = zip(*pts)
    return float(np.interp(t, xs, vs))


def _spoken(d):
    """DriveNavigator.spoken(_:) for the distances that matter here."""
    if d >= 1000:
        return f"{d / 1000:.1f} kilometers"
    return f"{int(max(10, round(d / 10) * 10))} meters"


def nav_texts(entries, t):
    """(heads-up route line, Shadow driver navigation text) at time t, from the latest
    spoken direction with the distance counted down by speed."""
    dirs = [e for e in entries if e["kind"] == "direction" and e["t"] <= t]
    if not dirs:
        return None, "Continue straight"
    cur = dirs[-1]
    text = cur["text"].split(". ")[-1].strip()
    m = re.match(r"In ([\d.]+) (meters?|kilometers?), (.*)", text)
    if m:
        d0 = float(m.group(1)) * (1000 if m.group(2).startswith("kilo") else 1)
        grid = np.linspace(cur["t"], t, 50)
        d = d0 - np.trapezoid([speed_at(entries, x) for x in grid], grid)
        act = m.group(3)
    else:
        d, act = None, text
    a = act.lower()
    route = None
    if d is not None and d > 0 and "destination" not in a:
        route = f"In {_spoken(d)}, {act[0].lower()}{act[1:]}"
    side = "left" if "left" in a.split(" onto")[0] else "right" if "right" in a.split(" onto")[0] else None
    if "arrived" in a:
        nav = "Stop"
    elif side and a.startswith(("turn", "keep", "bear")):
        verb = ("Keep " if a.startswith(("keep", "bear")) else "Turn ") + side
        if d is not None and d > 20:
            nav = "Continue straight" if d > 1000 else f"{verb} in {int(round(d / 10) * 10)}m"
        elif t - cur["t"] > 12:
            nav = "Continue straight"
        else:
            nav = verb
    else:
        nav = "Continue straight"
    return route, nav
