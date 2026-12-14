"""Fine-tune the heads-up answer with a small LoRA adapter, from recorded drives.

    # 1. Training targets from replays (headsup_sweep.py 2x0 + verify_probe.py 2x0 rows):
    python finetune_headsup.py data <out.jsonl> <drive>=<sweep.jsonl>=<verify.jsonl> ...
    # 2. Train (adapter weights to a .safetensors file):
    python finetune_headsup.py train <data.jsonl> <adapter.safetensors> [--steps 600]
    # 3. Fuse into a new 4-bit checkpoint folder for the phone:
    python finetune_headsup.py fuse <adapter.safetensors> <out folder>

Targets are self-distilled: the yes/no check (which is more precise than the look) decides
what the look should have said. Where the check is sure something is there (P(yes) >= HI)
and the look named it, the look's own sentence is kept; where the look named it but did not
pass the check, or gave a command, and no check is above LO, the target is "Nothing needs
attention."; where the check is sure but the look said nothing, the target is a plain
sentence naming the thing. Anything in between is left out. Commands ("Stop and go") are
always replaced. The adapter so learns to answer like look + check together, without
the phantom cyclists and the commands.

Set ALPAMAYO_QA_ADAPTER to an adapter file to make headsup_sweep.py and verify_probe.py
use it (see load_with_adapter).
"""
import argparse, json, os, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import headsup_sweep as hs  # noqa: E402
from headsup_sweep import converter, reference, mx, Image, AutoTokenizer, MODEL, SIZES  # noqa: E402
from headsup_filters import verdict, category  # noqa: E402
from headsup_lib import QUESTION_TAIL  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402

HI, LO = 0.35, 0.1
NOTHING = "Nothing needs attention."
PLAIN = {
    "ped": "A person is visible ahead.",
    "cyclist": "A cyclist is visible ahead.",
    "vehicle": "A vehicle is ahead in our path.",
    "bus": "A bus is visible ahead.",
    "cones": "Road works are visible ahead.",
}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


# ----------------------------------------------------------------------------- LoRA


class LoRA(nn.Module):
    """y = base(x) + scale * (x A) B, with the base layer frozen (quantized or not)."""

    def __init__(self, base, rank=8, alpha=16.0):
        super().__init__()
        self.base = base
        if hasattr(base, "scales"):
            out_dim = base.weight.shape[0]
            in_dim = base.weight.shape[1] * 32 // base.bits
        else:
            out_dim, in_dim = base.weight.shape
        self.scale = alpha / rank
        self.lora_a = mx.random.normal((in_dim, rank)) * (1.0 / np.sqrt(in_dim))
        self.lora_b = mx.zeros((rank, out_dim))

    def __call__(self, x):
        y = self.base(x)
        z = (x.astype(mx.float32) @ self.lora_a) @ self.lora_b
        return y + (self.scale * z).astype(y.dtype)


def add_lora(model, rank=8, alpha=16.0):
    model.freeze()
    for layer in model.language_model.model.layers:
        for name in TARGETS:
            setattr(layer.self_attn, name, LoRA(getattr(layer.self_attn, name), rank, alpha))
    for layer in model.language_model.model.layers:
        for name in TARGETS:
            getattr(layer.self_attn, name).unfreeze(keys=["lora_a", "lora_b"], recurse=False)
    return model


def adapter_weights(model):
    out = {}
    for i, layer in enumerate(model.language_model.model.layers):
        for name in TARGETS:
            m = getattr(layer.self_attn, name)
            out[f"layers.{i}.{name}.lora_a"] = m.lora_a
            out[f"layers.{i}.{name}.lora_b"] = m.lora_b
    return out


def load_with_adapter(model_dir, adapter=None):
    """The checkpoint, with an adapter file applied when given (or $ALPAMAYO_QA_ADAPTER)."""
    model = reference.load(model_dir)
    adapter = adapter or os.environ.get("ALPAMAYO_QA_ADAPTER")
    if adapter:
        meta = json.loads(Path(adapter).with_suffix(".json").read_text())
        add_lora(model, meta["rank"], meta["alpha"])
        weights = mx.load(adapter)
        for i, layer in enumerate(model.language_model.model.layers):
            for name in TARGETS:
                m = getattr(layer.self_attn, name)
                m.lora_a = weights[f"layers.{i}.{name}.lora_a"]
                m.lora_b = weights[f"layers.{i}.{name}.lora_b"]
        mx.eval(model.parameters())
    return model


# ----------------------------------------------------------------------------- data


def make_data(args):
    rows = []
    for spec in args.drives:
        drive, sweep, verify = spec.split("=")
        checks = {}
        for line in open(verify):
            r = json.loads(line)
            if r.get("config") == "2x0":
                checks[r["t"]] = {c: r[c] for c in PLAIN if c in r}
        for line in open(sweep):
            r = json.loads(line)
            if r["kind"] != "look" or r["config"] != "2x0" or r["t"] not in checks:
                continue
            yes = checks[r["t"]]
            v = verdict(r["text"].replace("<think></think>", ""))
            named = category(v[1]) if v[0] == "speak" else None
            best = max(yes, key=yes.get)
            target = None
            if named and named in yes and yes[named] >= HI:
                target = v[1]                      # confirmed: keep its own words
            elif max(yes.values()) < LO and v[0] in ("speak", "command", "nothing", "light"):
                target = NOTHING                   # nothing there
            elif v[0] in ("nothing", "command") and yes[best] >= HI and best in PLAIN and best != "vehicle":
                # (Not for vehicles: a car ahead in a queue is no heads-up.)
                target = PLAIN[best]               # missed something the check is sure of
            if target is None:
                continue
            rows.append({"drive": drive, "t": r["t"], "frames": r["frames"], "route": r["route"],
                         "answer": r["text"], "yes": yes, "target": target})
    with open(args.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    kinds = {}
    for r in rows:
        k = "nothing" if r["target"] == NOTHING else ("plain" if r["target"] in PLAIN.values() else "kept")
        kinds[k] = kinds.get(k, 0) + 1
    print(f"{len(rows)} rows: {kinds}")


# ----------------------------------------------------------------------------- train


def train(args):
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL))
    assets = json.loads((MODEL / "preprocessor_config.json").read_text())
    prompt = assets["qa_prompt"]
    model = reference.load(MODEL)
    add_lora(model, args.rank, args.alpha)
    merge = model.config["vision_config"]["spatial_merge_size"] ** 2
    eos = model.config["eos_token_id"][0]
    enc = lambda s: converter.encode(tokenizer, s)  # noqa: E731
    lo, hi = SIZES[0]
    settings = {k: assets[k] for k in ("patch_size", "merge_size", "image_mean", "image_std")}
    settings.update(min_pixels=lo, max_pixels=hi)

    data = [json.loads(l) for l in open(args.data)]
    random.Random(0).shuffle(data)
    # Balance: no more "nothing" rows than twice the others.
    others = [r for r in data if r["target"] != NOTHING]
    nothing = [r for r in data if r["target"] == NOTHING][: max(2 * len(others), 50)]
    data = others + nothing
    random.Random(1).shuffle(data)
    print(f"training on {len(data)} rows ({len(others)} naming something)")

    feature_cache = {}

    def sample(r):
        key = (r["drive"], tuple(r["frames"]))
        frames_dir = Path(r["drive"]) / "replay-frames"
        if key not in feature_cache:
            pre = [reference.preprocess_image(Image.open(frames_dir / f"{i:05d}.jpg"), settings) for i in r["frames"]]
            patches = np.concatenate([p for p, _ in pre])
            grids = [g for _, g in pre]
            feats = model.image_features(mx.array(patches), grids)
            mx.eval(feats)
            feature_cache[key] = (feats, grids)
        feats, grids = feature_cache[key]
        counts = [g[1] * g[2] // merge for g in grids]
        question = (f"Navigation: {r['route']}. " if r["route"] else "") + QUESTION_TAIL
        ids = converter.assemble_prompt_ids(prompt, enc, question, counts)
        # The model opens every answer with an empty think block.
        answer = enc("<think></think>" + r["target"])
        return ids, answer + [eos], feats, grids

    lm = model.language_model
    image_id = model.config["image_token_id"]
    mstep = model.config["vision_config"]["spatial_merge_size"]

    def loss_fn(ids, answer, feats, grids):
        tokens = ids + answer
        emb = lm.model.embed_tokens(mx.array([tokens], dtype=mx.int32))
        where = mx.array([i for i, t in enumerate(tokens) if t == image_id], dtype=mx.int32)
        emb[0, where] = feats.astype(emb.dtype)
        pos, _ = reference.mrope_positions(tokens, grids, image_id, mstep, start=0)
        hidden = lm.hidden(emb, pos, None)
        start = len(ids) - 1
        logits = model.logits(hidden[:, start:-1, :])
        targets = mx.array([answer], dtype=mx.int32)
        return nn.losses.cross_entropy(logits, targets).mean()

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    opt = optim.AdamW(learning_rate=optim.cosine_decay(args.lr, args.steps), weight_decay=0.0)
    t0 = time.time()
    running = None
    for step in range(args.steps):
        r = data[step % len(data)]
        ids, answer, feats, grids = sample(r)
        loss, grads = loss_and_grad(ids, answer, feats, grids)
        opt.update(model, grads)
        mx.eval(model.trainable_parameters(), opt.state, loss)
        running = float(loss) if running is None else 0.95 * running + 0.05 * float(loss)
        if step % 25 == 0 or step == args.steps - 1:
            print(f"step {step:4d} loss {running:.3f}  {time.time() - t0:.0f}s", flush=True)
    mx.save_safetensors(args.adapter, adapter_weights(model))
    Path(args.adapter).with_suffix(".json").write_text(json.dumps({"rank": args.rank, "alpha": args.alpha, "steps": args.steps, "lr": args.lr, "rows": len(data)}))
    print("saved", args.adapter)


# ----------------------------------------------------------------------------- fuse


def fuse(args):
    """Adds each adapter's delta to its layer's weight (dequantized) and quantizes again with
    the checkpoint's own settings, into a copy of the checkpoint folder."""
    import shutil
    src = MODEL
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("*.safetensors", "vision.mlmodelc", "vision.mlpackage"))
    config = json.loads((src / "config.json").read_text())
    q = config["quantization"]
    meta = json.loads(Path(args.adapter).with_suffix(".json").read_text())
    scale = meta["alpha"] / meta["rank"]
    adapter = mx.load(args.adapter)
    for file in sorted(src.glob("*.safetensors")):
        weights = mx.load(str(file))
        changed = 0
        for key in list(weights):
            if not key.endswith(".weight") or ".self_attn." not in key or "language_model" not in key:
                continue
            name = key.split(".")[-2]
            if name not in TARGETS:
                continue
            layer = int(key.split("layers.")[1].split(".")[0])
            prefix = key[: -len(".weight")]
            a = adapter[f"layers.{layer}.{name}.lora_a"]
            b = adapter[f"layers.{layer}.{name}.lora_b"]
            override = q.get(prefix) if isinstance(q.get(prefix), dict) else {}
            gs, bits = override.get("group_size", q["group_size"]), override.get("bits", q["bits"])
            w = mx.dequantize(weights[key], weights[prefix + ".scales"], weights.get(prefix + ".biases"), gs, bits)
            w = (w.astype(mx.float32) + scale * (a @ b).T).astype(mx.bfloat16)
            wq, s, bq = mx.quantize(w, gs, bits)
            weights[key], weights[prefix + ".scales"], weights[prefix + ".biases"] = wq, s, bq
            changed += 1
        mx.save_safetensors(str(out / file.name), weights, metadata={"format": "mlx"})
        print(file.name, "layers changed:", changed)
    for extra in ("vision.mlmodelc", "vision.mlpackage"):
        if (src / extra).exists():
            shutil.copytree(src / extra, out / extra)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data"); d.add_argument("out"); d.add_argument("drives", nargs="+")
    t = sub.add_parser("train"); t.add_argument("data"); t.add_argument("adapter")
    t.add_argument("--steps", type=int, default=600); t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=8); t.add_argument("--alpha", type=float, default=16.0)
    f = sub.add_parser("fuse"); f.add_argument("adapter"); f.add_argument("out")
    args = ap.parse_args()
    {"data": make_data, "train": train, "fuse": fuse}[args.cmd](args)


if __name__ == "__main__":
    main()
