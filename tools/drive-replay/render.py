"""Render an overlay video of a replayed or logged drive.

    python render.py <drive.mov> <results.json | log.jsonl> <out.mp4> <shadow|path|log>

shadow: reasoning every 5 s and at directions; path: also the planned path (approximate
projection), from run_shadow.py results. log: the Shadow driver looks the phone logged
(kind "shadow" in log.jsonl), with the direction and sync check; no path.
"""
import sys, json, subprocess, textwrap, re, math
import numpy as np, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from intent import intent, sync
from PIL import Image, ImageDraw, ImageFont

mov, src, out, mode = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
if src.endswith(".jsonl"):
    from shadow_lib import ts
    entries = [json.loads(l) for l in open(src) if l.strip()]
    v0 = ts([e for e in entries if e["kind"] == "video"][-1]["time"])
    rows, spoken = [], None
    for e in entries:
        if e["kind"] == "direction": spoken = e["text"]
        if e["kind"] != "shadow": continue
        rows.append({"t": ts(e["time"]) - v0 - (e.get("latency") or 0), "kind": "grid5", "spoken": e.get("direction") or spoken,
                     "nav": e.get("route") or "", "speed": e.get("speed") or 0, "cot": e["text"], "meta": "",
                     "sync_logged": (e.get("sync"), None if e.get("ignoresDirection") is None else not e["ignoresDirection"])})
    res = {"rows": rows}
else:
    res = json.load(open(src))
W, H, FPS = 1280, 720, 30
rows = res["rows"]
for r_ in rows:
    if "xyz" in r_:
        r_["intent"] = intent(r_["xyz"]); r_["sync"] = sync(r_["nav"], r_["intent"])
    else:
        r_["intent"] = None; r_["sync"] = r_["sync_logged"]
text_rows = [r for r in rows if r["kind"] in ("grid5", "turn")] if mode == "shadow" else rows
F = lambda s, b=False: ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if b else "/System/Library/Fonts/Supplemental/Arial.ttf", s)
fT, fA, fS = F(28, True), F(28), F(20)

def latest(rs, t):
    c = None
    for r in rs:
        if r["t"] <= t: c = r
    return c

def say(r):
    c = r["cot"].strip()
    if re.match(r"^<N\w*>?$", c) or c == "":
        c = "carry on as normal (no reasoning: <NOMINAL>)"
    elif c.startswith("<N"):
        c = re.sub(r"^<N\w*>?[,.]?\s*", "", c) + "  [<NOMINAL> token garbled]"
    if r.get("meta"): c += "  " + r["meta"]
    if r.get("over64"): c += "  [>64 tokens]"
    return c

# camera: 1.2 m high, 1.5 m ahead of rear axle, pitched 5 deg down, 65 deg horizontal FOV
fx = (W / 2) / math.tan(math.radians(32.5)); cx, cy = W / 2, H / 2; th = math.radians(5)
def project(p):
    x, y, z = p
    Xc, Yc, Zc = -y, 1.2 - z, x - 1.5
    Y2 = Yc * math.cos(th) - Zc * math.sin(th)
    Z2 = Yc * math.sin(th) + Zc * math.cos(th)
    if Z2 < 2.0: return None
    return (cx + fx * Xc / Z2, cy + fx * Y2 / Z2)

def ribbon(xyz):
    p = np.array(xyz)
    L, R = [], []
    for i in range(len(p)):
        a, b = p[max(i - 1, 0)], p[min(i + 1, len(p) - 1)]
        d = b[:2] - a[:2]; n = np.linalg.norm(d)
        if n < 1e-3: continue
        nl = np.array([-d[1], d[0]]) / n * 0.9
        l = project((p[i, 0] + nl[0], p[i, 1] + nl[1], 0)); r = project((p[i, 0] - nl[0], p[i, 1] - nl[1], 0))
        if l and r: L.append(l); R.append(r)
    return L, R


def draw_wheel(d, cx_, cy_, rad, deg, colour):
    d.ellipse([cx_-rad-6, cy_-rad-6, cx_+rad+6, cy_+rad+6], fill=(0, 0, 0, 140))
    d.ellipse([cx_-rad, cy_-rad, cx_+rad, cy_+rad], outline=colour, width=9)
    a = math.radians(-deg)  # positive = left = counter-clockwise on screen
    for off in (90, 210, 330):
        b = a + math.radians(off)
        d.line([cx_, cy_, cx_ + rad * math.cos(b), cy_ - rad * math.sin(b)], fill=colour, width=7)
    tb = a + math.radians(90)
    d.ellipse([cx_ + rad*math.cos(tb) - 8, cy_ - rad*math.sin(tb) - 8, cx_ + rad*math.cos(tb) + 8, cy_ - rad*math.sin(tb) + 8], fill=(255, 80, 80, 255))
    d.ellipse([cx_-14, cy_-14, cx_+14, cy_+14], fill=colour)

def clock(t): return f"{int(t)//60}:{int(t)%60:02d}"

dec = subprocess.Popen(["ffmpeg", "-v", "error", "-noautorotate", "-i", mov, "-vf", f"scale={W}:{H},fps={FPS}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
n = 0
while True:
    buf = dec.stdout.read(W * H * 3)
    if len(buf) < W * H * 3 or n >= int(os.environ.get("MAXFRAMES", "999999")): break
    t = n / FPS; n += 1
    im = Image.frombytes("RGB", (W, H), buf).convert("RGBA")
    ov = Image.new("RGBA", (W, H)); d = ImageDraw.Draw(ov)
    r = latest(rows, t); tr = latest(text_rows, t)
    if mode == "path" and r:
        L, R = ribbon(r["xyz"])
        if len(L) > 1:
            d.polygon(L + R[::-1], fill=(0, 200, 255, 70))
            d.line(L, fill=(0, 220, 255, 220), width=4); d.line(R, fill=(0, 220, 255, 220), width=4)
        d.text((W - 16, 340), "Planned path: APPROXIMATE projection", font=fS, fill=(0, 220, 255, 255), anchor="ra", stroke_width=2, stroke_fill=(0, 0, 0, 255))
    spoken = (tr or r or {}).get("spoken") or "No direction yet"
    top = f"{clock(t)}   |   {spoken}"
    if tr: top2 = f"model nav input: \"{tr['nav']}\"   speed ~{tr['speed']*3.6:.0f} km/h (from log)"
    else: top2 = ""
    d.rectangle([0, 0, W, 58 if not top2 else 84], fill=(0, 0, 0, 150))
    d.text((16, 12), top, font=fT, fill="white"); 
    if top2: d.text((16, 52), top2, font=fS, fill=(200, 200, 200, 255))
    if tr:
        it = tr["intent"]; lab, ok = tr["sync"]; lab = lab or "n/a"
        col = (90, 220, 120, 255) if ok else (255, 90, 90, 255) if ok is False else (200, 200, 200, 255)
        wx, wy = W - 110, 200
        if it: draw_wheel(d, wx, wy, 70, it["wheel_deg"], (230, 230, 230, 255))
    if tr and tr["intent"]:
        it = tr["intent"]; wx, wy = W - 110, 200
        side = "left" if it["wheel_deg"] > 5 else "right" if it["wheel_deg"] < -5 else "centre"
        d.text((wx, wy + 92), f"wheel ~{abs(it['wheel_deg'])}° {side}" if side != "centre" else "wheel centred", font=fS, fill="white", anchor="ma", stroke_width=2, stroke_fill=(0, 0, 0, 255))
        d.text((wx, wy + 118), it["speed_intent"], font=fS, fill="white", anchor="ma", stroke_width=2, stroke_fill=(0, 0, 0, 255))
    if tr:
        bw = d.textlength("Direction sync - " + lab, font=fS) + 24
        d.rounded_rectangle([16, 100, 16 + bw, 136], 8, fill=(0, 0, 0, 170), outline=col, width=3)
        d.text((28, 107), "Direction sync - " + lab, font=fS, fill=col)
    if tr:
        lines = textwrap.wrap("Model would: " + say(tr), 80)[:3]
        h = 20 + 36 * len(lines)
        d.rectangle([0, H - h - 24, W, H], fill=(0, 0, 0, 160))
        for i, ln in enumerate(lines):
            d.text((16, H - h - 14 + 36 * i), ln, font=fA, fill=(255, 230, 120, 255))
        d.text((W - 16, H - 22), f"look at {clock(tr['t'])}{'.'+str(int(tr['t']*10)%10) if tr['t']%1 else ''} · advice only, not an instruction", font=fS, fill=(180, 180, 180, 255), anchor="rd")
    enc.stdin.write(Image.alpha_composite(im, ov).convert("RGB").tobytes())
enc.stdin.close(); enc.wait(); dec.kill()
print("frames", n)
