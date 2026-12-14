"""Ask the model to describe the scene at regular times in a recorded drive, for the
showcase clips.

    python describe.py <drive folder> <start s> <length s> <out.jsonl> [--step 5]
                       [--ignore-rotation] [--question "..."]

Runs the phone's 4-bit checkpoint on the Mac (convert/.venv) with the newest two frames,
0.5 s apart, at each time. Rows: {"t": seconds into drive.mov, "text": ..., "total_s": ...}.
"""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from headsup_sweep import MODEL, SIZES, converter, reference, generate  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

QUESTION = ("Describe the driving scene ahead in two short sentences: the road, the "
            "traffic and anything the driver should watch for.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drive")
    ap.add_argument("start", type=float)
    ap.add_argument("length", type=float)
    ap.add_argument("out")
    ap.add_argument("--step", type=float, default=5.0)
    ap.add_argument("--ignore-rotation", action="store_true")
    ap.add_argument("--question", default=QUESTION)
    ap.add_argument("--max-tokens", type=int, default=60)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL))
    assets = json.loads((MODEL / "preprocessor_config.json").read_text())
    prompt = assets["qa_prompt"]
    model = reference.load(MODEL)
    merge = model.config["vision_config"]["spatial_merge_size"] ** 2
    eos = set(model.config.get("eos_token_id", []))
    enc = lambda s: converter.encode(tokenizer, s)  # noqa: E731
    lo, hi = SIZES[0]
    settings = {k: assets[k] for k in ("patch_size", "merge_size", "image_mean", "image_std")}
    settings.update(min_pixels=lo, max_pixels=hi)
    mov = str(Path(args.drive) / "drive.mov")
    rot = ["-noautorotate"] if args.ignore_rotation else []

    def frame(t):
        with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
            subprocess.run(["ffmpeg", "-v", "error", "-y"] + rot + ["-ss", f"{t:.2f}", "-i", mov,
                            "-frames:v", "1", "-vf", "scale='if(gt(iw,ih),960,-2)':'if(gt(iw,ih),-2,960)'",
                            f.name], check=True)
            return reference.preprocess_image(Image.open(f.name), settings)

    with open(args.out, "w") as fh:
        for t in np.arange(args.start, args.start + args.length + 1e-6, args.step):
            pre = [frame(t - 0.5), frame(t)]
            patches = np.concatenate([p for p, _ in pre])
            grids = [g for _, g in pre]
            counts = [g[1] * g[2] // merge for g in grids]
            ids = converter.assemble_prompt_ids(prompt, enc, args.question, counts)
            toks, _, _, _, total = generate(model, ids, patches, grids, args.max_tokens, eos)
            text = tokenizer.decode(toks, skip_special_tokens=True).replace("<think></think>", "").strip()
            fh.write(json.dumps({"t": round(float(t), 2), "text": text, "total_s": round(total, 2)}) + "\n")
            fh.flush()
            print(f"{t:7.1f} {total:5.2f}s {text}", flush=True)


if __name__ == "__main__":
    main()
