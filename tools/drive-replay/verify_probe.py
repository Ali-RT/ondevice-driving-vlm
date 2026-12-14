"""For every look time of a replayed drive, ask the model a yes/no check per heads-up
category ("Is there a cyclist ...? Answer yes or no.") and record P(yes), read from the
first answer token after the empty think block. One prefill per question, no decoding.

    python verify_probe.py <drive folder> <out.jsonl> [--frames DIR] [--configs 4x0,2x2]

Same frames, checkpoint and image sizes as headsup_sweep.py.
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import headsup_sweep as hs  # noqa: E402
from headsup_sweep import converter, reference, mx, Image, AutoTokenizer, MODEL, SIZES  # noqa: E402

# Keep in step with HeadsUpCategory.checkQuestion in App/AlpamayoQA/DriveTuning.swift.
CHECKS = {
    "ped": "a person on or beside the road",
    "cyclist": "a cyclist",
    "vehicle": "another vehicle on the road",
    "bus": "a bus",
    "cones": "traffic cones or road works",
}


def check_question(thing):
    return f"Is there {thing} in front of the car right now? Answer yes or no."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drive")
    ap.add_argument("out")
    ap.add_argument("--frames")
    ap.add_argument("--step", type=float, default=2.5)
    ap.add_argument("--configs", default="4x0,2x2")
    ap.add_argument("--times", help="comma-separated look times instead of the grid")
    args = ap.parse_args()
    drive = Path(args.drive)
    frames = sorted((Path(args.frames) if args.frames else drive / "replay-frames").glob("*.jpg"))
    duration = (len(frames) - 1) / 2.0

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL))
    assets = json.loads((MODEL / "preprocessor_config.json").read_text())
    prompt = assets["qa_prompt"]
    if os.environ.get("ALPAMAYO_QA_ADAPTER"):
        from finetune_headsup import load_with_adapter
        model = load_with_adapter(MODEL)
    else:
        model = reference.load(MODEL)
    merge = model.config["vision_config"]["spatial_merge_size"] ** 2
    enc = lambda s: converter.encode(tokenizer, s)  # noqa: E731
    think = enc("<think></think>")
    vocab = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    yes = [i for i, t in enumerate(vocab) if t and t.replace("Ġ", "").strip().lower() == "yes"]
    no = [i for i, t in enumerate(vocab) if t and t.replace("Ġ", "").strip().lower() == "no"]
    print("yes ids", yes, "no ids", no)

    cache = {}
    def frame_patches(i, size):
        if (i, size) not in cache:
            lo, hi = SIZES[size]
            settings = {k: assets[k] for k in ("patch_size", "merge_size", "image_mean", "image_std")}
            settings.update(min_pixels=lo, max_pixels=hi)
            cache[(i, size)] = reference.preprocess_image(hs.crop(Image.open(frames[i]), size), settings)
        return cache[(i, size)]

    out = Path(args.out)
    done = set()
    if out.exists():
        done = {(r["t"], r["config"]) for r in map(json.loads, out.read_text().splitlines())}
    with out.open("a") as fh:
        grid = [round(x, 2) for x in np.arange(5.0, duration + 1e-6, args.step)]
        if args.times:
            grid = [float(x) for x in args.times.split(",")]
        for t in grid:
            for config in args.configs.split(","):
                if (t, config) in done:
                    continue
                n, size = (int(x) for x in config.split("x"))
                idx = [min(max(int(round((t - 0.5 * k) * 2)), 0), len(frames) - 1)
                       for k in range(n - 1, -1, -1)]
                pre = [frame_patches(i, size) for i in idx]
                patches = np.concatenate([p for p, _ in pre])
                grids = [g for _, g in pre]
                counts = [g[1] * g[2] // merge for g in grids]
                row = {"t": t, "config": config}
                for cat, thing in CHECKS.items():
                    ids = converter.assemble_prompt_ids(prompt, enc, check_question(thing), counts) + think
                    logits, _ = model.prefill(ids, patches, grids, model.new_cache())
                    lp = logits[0, -1].astype(mx.float32)
                    lp = lp - mx.logsumexp(lp)
                    p = np.exp(np.array(lp))
                    row[cat] = round(float(p[yes].sum()), 4)
                    row[cat + "_no"] = round(float(p[no].sum()), 4)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(t, config, {k: row[k] for k in CHECKS}, flush=True)


if __name__ == "__main__":
    main()
