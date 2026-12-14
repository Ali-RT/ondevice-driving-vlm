"""Replay a recorded drive with Alpamayo 2 Edge's native driving prompt on the Mac:
chain-of-causation reasoning plus the 64-waypoint planned path (action expert) per look.

    python run_shadow.py <drive folder with log.jsonl + drive.mov> <out.json>

Looks every 1 s and at each spoken direction; extracts frames at 2 fps (upright, longest
side 960) into <drive folder>/replay-frames on first use. Results are appended to
<out>.rows.jsonl as they come, so an interrupted run resumes.
"""
import sys, time, json, re, os, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np
from shadow_lib import *
from mlx_vlm import load
import mlx.core as mx
import mlx_vlm.models.alpamayo2_edge.alpamayo2_edge as A
_orig = A._sample_next_tokens
ST = {"ban": False, "toks": [], "top": None}
def _patched(logits, **kw):
    if not ST["toks"]:
        lp = np.array(logits[0] - mx.logsumexp(logits[0]))
        ST["top"] = [(int(i), round(float(np.exp(lp[i])), 3)) for i in np.argsort(-lp)[:5]]
        if ST["ban"]:
            logits = logits.at[:, BAN].add(-1e9)
    t = _orig(logits, **kw)
    ST["toks"].append(int(np.array(t)[0]))
    return t
A._sample_next_tokens = _patched

drive, out = Path(sys.argv[1]), Path(sys.argv[2])
frames_dir = drive / "replay-frames"
if not any(frames_dir.glob("*.jpg")):
    frames_dir.mkdir(exist_ok=True)
    # -noautorotate: some drive.mov files carry a wrong 90-degree tag (phone held landscape).
    subprocess.run(["ffmpeg", "-v", "error", "-noautorotate", "-i", str(drive / "drive.mov"), "-vf",
                    "fps=2,scale='if(gt(iw,ih),960,-2)':'if(gt(iw,ih),-2,960)'", "-q:v", "3",
                    "-start_number", "0", str(frames_dir / "%05d.jpg")], check=True)
entries = load_log(drive)
frames = sorted(frames_dir.glob("*.jpg"))
duration = (len(frames) - 1) / 2.0
dirs = [e for e in entries if e["kind"] == "direction"]
spd_pts = sorted((e["t"], e["speed"]) for e in entries if e.get("speed") is not None)

def speed_at(t):
    xs, vs = zip(*spd_pts)
    return float(np.interp(t, xs, vs))

def nav_at(t):
    """(spoken text, model nav text) using the latest direction, distance counted down by speed."""
    cur = None
    for e in dirs:
        if e["t"] <= t: cur = e
    if cur is None:
        return None, "Continue straight"
    text = cur["text"].split(". ")[-1]
    m = re.match(r"In (\d+) meters?, (.*)", text)
    if m:
        d0, act = float(m.group(1)), m.group(2)
        ts_ = np.linspace(cur["t"], t, 50)
        d = d0 - np.trapezoid([speed_at(x) for x in ts_], ts_) if t > cur["t"] else d0
        act = act.strip()
    else:
        d, act = None, text.strip()
    a = act.lower()
    if a.startswith("turn left") or a.startswith("turn right"):
        verb = "Turn left" if "left" in a.split(" onto")[0] else "Turn right"
        if d is not None and d > 5:
            return cur["text"], f"{verb} in {int(round(d / 10.0) * 10)}m"
        if t - cur["t"] > 12 and d is None:
            return cur["text"], "Continue straight"
        return cur["text"], verb
    if "destination" in a and "you have arrived" not in a:
        if d is not None and d > 5:
            return cur["text"], "Continue straight"
        return cur["text"], "Pull over on the right"
    if "arrived" in a:
        return cur["text"], "Stop"
    return cur["text"], "Continue straight"

model, proc = load(CKPT)
tok = proc.tokenizer
BAN = tok.encode("<N", add_special_tokens=False)[0]
ANCHOR = int(model.config.traj_ids["future_start"])

def run(t, hist_mode="speed"):
    idx, imgs = frames_at(frames, t)
    spoken, nav = nav_at(t)
    v = speed_at(t)
    inp = model.prepare_driving_inputs(sample(imgs, t, v, "zero" if hist_mode == "zero" else "speed"), proc, nav_text=nav)
    if hist_mode == "none":
        txt = re.sub(r"\n<\|traj_history_start\|>(<\|traj_history\|>)+<\|traj_history_end\|>", "", inp["prompt_text"])
        assert "<|traj_history" not in txt
        po = proc(text=txt, images=list(imgs), pixel_bounds=[(163840, 196608)] * 4, padding=False, return_mm_token_type_ids=True)
        inp = {**inp, "tokenized_data": dict(po), "prompt_text": txt}
    def attempt(ban):
        ST.update(ban=ban, toks=[], top=None)
        s0 = time.time()
        try:
            xyz, rot, _, ex = model.sample_trajectories(inp, tokenizer=tok, temperature=0.0, max_generation_length=96, seed=0)
            cot, meta, anchored = str(ex["cot"][0, 0, 0]), str(ex["meta_action"][0, 0, 0]), True
        except ValueError:
            toks = ST["toks"]
            cot = tok.decode(toks[:96], skip_special_tokens=True).replace("<think></think>", "").strip()
            meta, anchored = "", False
            xyz, rot, _, ex = model.sample_trajectories(inp, tokenizer=tok, temperature=0.0, reasoning_mode="none", seed=0)
        n = ST["toks"].index(ANCHOR) if ANCHOR in ST["toks"] else len(ST["toks"])
        return {"cot": cot, "meta": meta, "anchored": anchored, "gen_tokens": n, "over64": n > 64,
                "seconds": round(time.time() - s0, 2), "step0_top5": [(tok.decode([i]), p) for i, p in (ST["top"] or [])],
                "xyz": np.round(xyz[0, 0, 0], 3).tolist()}
    a = attempt(False)
    row = {"t": t, "frames": idx, "spoken": spoken, "nav": nav, "speed": round(v, 2), "hist": hist_mode, **a}
    if a["cot"].startswith("<N") and a["cot"] != "<NOMINAL>":
        b = attempt(True)
        row.update({"cot_raw": a["cot"], "xyz_raw": a["xyz"], "cot": b["cot"], "meta": b["meta"], "xyz": b["xyz"],
                    "forced": True, "anchored": b["anchored"], "gen_tokens": b["gen_tokens"], "over64": b["over64"]})
    return row

turn_times = sorted({round(e["t"], 1) for e in dirs if 0 <= e["t"] <= duration})
grid = [float(x) for x in np.arange(2.0, duration + 1e-6, 1.0)]
part = out.with_suffix(".rows.jsonl")
done = {json.loads(l)["t"]: json.loads(l) for l in part.read_text().splitlines()} if part.exists() else {}
rows = []
for t in sorted(set(grid) | set(turn_times)):
    if t in done:
        rows.append(done[t]); continue
    r = run(t)
    r["kind"] = "turn" if t in turn_times else ("grid5" if abs(t % 5) < 1e-6 else "grid1")
    rows.append(r)
    with part.open("a") as fh: fh.write(json.dumps(r) + "\n")
    print(f"{int(t)//60}:{t%60:04.1f} {r['seconds']:.2f}s v={r['speed']:.1f} nav={r['nav']!r} | {r['cot']!r} {r['meta']!r}", flush=True)
# history comparison at the turn moments and a few grid points
comp = []
for t in turn_times + [30.0, 90.0, 140.0]:
    if t > duration: continue
    for hm in ("zero", "speed", "none"):
        try: comp.append(run(t, hm))
        except Exception as e: print("cmp fail", t, hm, e); continue
        print("  cmp", t, hm, repr(comp[-1]["cot"]), flush=True)
out.write_text(json.dumps({"duration": duration, "rows": rows, "compare": comp}, indent=0))
