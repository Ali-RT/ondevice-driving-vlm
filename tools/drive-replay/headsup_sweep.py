"""Replay a drive's heads-up looks (and Shadow driver looks) with the phone's quantized
checkpoint, for several frame counts and image sizes, recording per-token log
probabilities.

    python headsup_sweep.py <drive folder> <out.jsonl> [--frames DIR] [--step 2.5]
                            [--configs 4x0,3x0,2x0,...] [--shadow 4x0,4x2]

The drive folder needs `log.jsonl` (for the spoken directions) and either `drive.mov`
or a folder of frames at 2 fps (upright, longest side 960), passed with --frames. A
config `NxS` means N frames (newest N, 0.5 s apart) at image size S, where S indexes
SIZES below. Rows are appended as they come, so an interrupted run resumes.

Runs with the converter's Python environment (convert/.venv), on the checkpoint in
convert/Alpamayo2-Edge-QA-MLX-q4 or $ALPAMAYO_QA_MODEL.
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "convert"))
import convert_alpamayo2_edge_qa as converter  # noqa: E402
import cosmos3_edge_reference as reference  # noqa: E402
import mlx.core as mx  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from headsup_lib import QUESTION_TAIL, nav_texts, speed_at, load_log  # noqa: E402

MODEL = Path(os.environ.get("ALPAMAYO_QA_MODEL", REPO / "convert/Alpamayo2-Edge-QA-MLX-q4"))

# (min_pixels, max_pixels). 0 is the checkpoint's own setting (320x576 for 16:9 frames,
# 180 tokens a frame); the others shrink the frame (16:9 sizes and tokens per frame).
SIZES = {
    0: (163_840, 196_608),  # 320x576, 180 tokens
    1: (98_304, 131_072),   # 256x480, 120 tokens
    2: (65_536, 98_304),    # 224x416, 91 tokens
    3: (49_152, 65_536),    # 192x320, 60 tokens
    # Cropped: the top 10% and bottom 30% (sky, dashboard and bonnet) are cut before
    # resizing. 4 keeps size 0's detail (about 108 tokens); 5 spends size 0's 180 tokens
    # on the cropped area (more detail on the road).
    4: (98_304, 117_965),
    5: (163_840, 196_608),
}
CROPS = {4: (0.10, 0.30), 5: (0.10, 0.30)}


def crop(image, size):
    """The frame with CROPS[size] (top, bottom fractions) cut off, or as it is."""
    if size not in CROPS:
        return image
    top, bottom = CROPS[size]
    w, h = image.size
    return image.crop((0, int(round(h * top)), w, int(round(h * (1 - bottom)))))
HEADSUP_MAX_TOKENS = 32
SHADOW_MAX_TOKENS = 64
FUTURE_START = 135_084
HISTORY_START, HISTORY_END, HISTORY_0 = 135_077, 135_079, 131_072
TASK = ("Your task: output the chain-of-thought reasoning of the driving process, then "
        "output the future trajectory.")


def history_tokens(speed):
    """The phone's straight-line ego history at a steady speed (AlpamayoDriving.swift)."""
    poses = [(-max(0.0, speed) * 0.1 * (19 - i), 0.0, 0.0) for i in range(20)]
    lo, hi = (-4, -4, -10), (4, 4, 10)
    out = []
    for a, b in zip(poses, poses[1:]):
        for axis in range(3):
            scaled = ((b[axis] - a[axis]) - lo[axis]) / (hi[axis] - lo[axis])
            out.append(HISTORY_0 + int(min(999, max(0, np.rint(scaled * 999)))))
    return out


def generate(model, tokens, patches, grids, max_tokens, stops):
    """Greedy decoding that also returns each chosen token's log probability and the gap
    to the runner-up (in log probability)."""
    cache = model.new_cache()
    t0 = time.time()
    logits, delta = model.prefill(tokens, patches, grids, cache)
    mx.eval(logits)
    prefill = time.time() - t0
    out, logprobs, margins = [], [], []
    for _ in range(max_tokens):
        row = logits[0, -1].astype(mx.float32)
        lp = row - mx.logsumexp(row)
        top2 = mx.topk(lp, 2)
        mx.eval(lp, top2)
        token = int(mx.argmax(lp).item())
        if token in stops:
            break
        best = float(lp[token].item())
        second = float(mx.sort(top2)[0].item())
        out.append(token)
        logprobs.append(round(best, 4))
        margins.append(round(best - second, 4))
        logits = model.step(token, delta, cache)
    return out, logprobs, margins, prefill, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drive")
    ap.add_argument("out")
    ap.add_argument("--frames")
    ap.add_argument("--step", type=float, default=2.5)
    ap.add_argument("--configs", default="4x0,3x0,2x0,1x0,4x1,3x1,2x1,4x2,3x2,2x2,4x3,2x3")
    ap.add_argument("--shadow", default="4x0,2x0,4x2,2x2")
    args = ap.parse_args()

    drive = Path(args.drive)
    frames_dir = Path(args.frames) if args.frames else drive / "replay-frames"
    if not any(frames_dir.glob("*.jpg")):
        frames_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(drive / "drive.mov"), "-vf",
                        "fps=2,scale='if(gt(iw,ih),960,-2)':'if(gt(iw,ih),-2,960)'", "-q:v", "3",
                        "-start_number", "0", str(frames_dir / "%05d.jpg")], check=True)
    frames = sorted(frames_dir.glob("*.jpg"))
    duration = (len(frames) - 1) / 2.0
    entries = load_log(drive)

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL))
    assets = json.loads((MODEL / "preprocessor_config.json").read_text())
    prompt = assets["qa_prompt"]
    if os.environ.get("ALPAMAYO_QA_ADAPTER"):
        from finetune_headsup import load_with_adapter
        model = load_with_adapter(MODEL)
    else:
        model = reference.load(MODEL)
    merge = model.config["vision_config"]["spatial_merge_size"] ** 2
    eos = set(model.config.get("eos_token_id", []))
    enc = lambda s: converter.encode(tokenizer, s)  # noqa: E731

    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["kind"], r["t"], r["config"]))

    cache = {}

    def frame_patches(i, size):
        key = (i, size)
        if key not in cache:
            lo, hi = SIZES[size]
            settings = {k: assets[k] for k in ("patch_size", "merge_size", "image_mean", "image_std")}
            settings.update(min_pixels=lo, max_pixels=hi)
            cache[key] = reference.preprocess_image(crop(Image.open(frames[i]), size), settings)
        return cache[key]

    jobs = [("look", c) for c in args.configs.split(",") if c] + \
           [("shadow", c) for c in args.shadow.split(",") if c]
    times = [round(t, 2) for t in np.arange(5.0, duration + 1e-6, args.step)]
    with out.open("a") as fh:
        for t in times:
            route, nav = nav_texts(entries, t)
            speed = speed_at(entries, t)
            for kind, config in jobs:
                if (kind, t, config) in done:
                    continue
                n, size = (int(x) for x in config.split("x"))
                idx = [min(max(int(round((t - 0.5 * k) * 2)), 0), len(frames) - 1)
                       for k in range(n - 1, -1, -1)]
                pre = [frame_patches(i, size) for i in idx]
                patches = np.concatenate([p for p, _ in pre])
                grids = [g for _, g in pre]
                counts = [g[1] * g[2] // merge for g in grids]
                if kind == "look":
                    question = (f"Navigation: {route}. " if route else "") + QUESTION_TAIL
                    ids = converter.assemble_prompt_ids(prompt, enc, question, counts)
                    stops, cap = eos, HEADSUP_MAX_TOKENS
                else:
                    image = prompt["image_token_id"]
                    ids = list(prompt["first_ids"][n - 1]) + [image] * counts[0]
                    for i in range(1, n):
                        ids += list(prompt["between_ids"][n - 1 - i]) + [image] * counts[i]
                    ids += list(prompt["question_prefix_ids"]) + enc("\n")
                    ids += [HISTORY_START] + history_tokens(speed) + [HISTORY_END]
                    ids += enc(f"\nNavigation input is: {nav}\n" + TASK)
                    ids += list(prompt["tail_ids"]) + enc("<think></think>")
                    stops, cap = eos | {FUTURE_START}, SHADOW_MAX_TOKENS
                toks, lps, margins, prefill, total = generate(model, ids, patches, grids, cap, stops)
                row = {"kind": kind, "t": t, "config": config, "frames": idx, "route": route,
                       "nav": nav, "speed": round(speed, 2), "prompt_tokens": len(ids),
                       "tokens": toks, "logprobs": lps, "margins": margins,
                       "pieces": [tokenizer.decode([x]) for x in toks],
                       "text": tokenizer.decode(toks, skip_special_tokens=False),
                       "prefill_s": round(prefill, 3), "total_s": round(total, 3)}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"{int(t)//60}:{t%60:04.1f} {kind:6s} {config} {total:.2f}s {row['text']!r}", flush=True)


if __name__ == "__main__":
    main()
