"""Steering intent from a planned path, and a sync check against the nav direction."""
import math, re
import numpy as np

WHEELBASE, RATIO = 2.9, 15.0

def intent(xyz):
    p = np.asarray(xyz)[:, :2]
    p = np.vstack([[0, 0], p])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    length = float(arc[-1])
    v01 = float(arc[10]) / 1.0          # m/s over first second
    v23 = float(arc[30] - arc[20]) / 1.0
    # curvature from the point ~2 s or >=6 m ahead
    k = int(min(len(p) - 1, max(20, np.searchsorted(arc, 6.0))))
    x, y = p[k]
    kappa = 2 * y / (x * x + y * y) if (x * x + y * y) > 1 else 0.0
    wheel = math.degrees(math.atan(WHEELBASE * kappa)) * RATIO
    wheel = max(-450, min(450, wheel))
    d = p[-1] - p[-6]
    heading = math.degrees(math.atan2(d[1], d[0])) if np.linalg.norm(d) > 0.3 else 0.0
    if length < 3:
        speed = "stopped / waiting"
    elif v23 - v01 < -1.0:
        speed = "slowing"
    elif v23 - v01 > 1.0:
        speed = "speeding up"
    else:
        speed = "holding speed"
    turn = "left" if heading > 30 else "right" if heading < -30 else "straight"
    return {"wheel_deg": round(wheel), "heading_deg": round(heading), "path_m": round(length, 1),
            "speed_intent": speed, "turn": turn}

def sync(nav, it):
    """(label, ok) comparing the nav direction with what the path does."""
    m = re.match(r"Turn (left|right)(?: in (\d+)m)?", nav)
    if it["path_m"] < 3:
        return "stopped, waiting", None
    if m:
        side, dist = m.group(1), m.group(2)
        due = dist is None or int(dist) < it["path_m"] - 5
        if due:
            if it["turn"] == side: return f"agrees: turns {side}", True
            if it["turn"] == "straight": return f"direction says turn {side}, path goes straight", False
            return f"wrong side: path turns {it['turn']}", False
        if it["turn"] == "straight": return f"agrees: straight until the {side} turn", True
        return f"turning {it['turn']} early (turn is {dist} m away)", False
    if it["turn"] == "straight": return "agrees: straight", True
    return f"path turns {it['turn']}, direction says {nav.lower()}", False
