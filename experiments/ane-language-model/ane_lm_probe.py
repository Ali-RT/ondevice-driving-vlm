"""Feasibility probe: how fast would the language model run on the Neural Engine?

    python ane_lm_probe.py [--layers 4] [--prefill 512] [--context 1024]

Builds a few decoder layers with the checkpoint's shapes (random fp16 weights: this measures
speed, not answers), converts them to Core ML (iOS 18, stateful KV cache), and times a
prefill of --prefill tokens and one decode step at --context on CPU+Neural Engine and on
the GPU. The per-layer times, scaled to the model's 28 layers plus the 135k-token head,
estimate the whole model. Run on the Mac; the iPhone's Neural Engine is of the same family.
"""
import argparse, json, tempfile, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import coremltools as ct

CFG = json.loads((Path(__file__).resolve().parents[2] / "convert/Alpamayo2-Edge-QA-MLX-q4/config.json").read_text())["text_config"]
D, H, KV, HD, FF = CFG["hidden_size"], CFG["num_attention_heads"], CFG["num_key_value_heads"], CFG["head_dim"], CFG["intermediate_size"]


class RMS(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(D))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMS(), RMS()
        self.q = nn.Linear(D, H * HD, bias=False)
        self.k = nn.Linear(D, KV * HD, bias=False)
        self.v = nn.Linear(D, KV * HD, bias=False)
        self.o = nn.Linear(H * HD, D, bias=False)
        self.f1 = nn.Linear(D, FF, bias=False)
        self.f2 = nn.Linear(FF, D, bias=False)


class Stack(nn.Module):
    """Layers with a KV cache held as Core ML state: keys/values [L, KV, ctx, HD]."""

    def __init__(self, layers, ctx, at):
        super().__init__()
        self.at = at  # where new keys go (fixed here: timing only)
        self.n = 1
        self.layers = nn.ModuleList([Layer() for _ in range(layers)])
        self.register_buffer("kc", torch.zeros(layers, KV, ctx, HD, dtype=torch.float16))
        self.register_buffer("vc", torch.zeros(layers, KV, ctx, HD, dtype=torch.float16))

    def forward(self, x, mask, pos):
        # x [1, n, D]; mask [1, 1, n, ctx]; pos [1] start index (int32)
        n = self.n
        p = self.at
        for i, l in enumerate(self.layers):
            h = l.n1(x)
            q = l.q(h).view(1, n, H, HD).transpose(1, 2)
            k = l.k(h).view(1, n, KV, HD).transpose(1, 2)
            v = l.v(h).view(1, n, KV, HD).transpose(1, 2)
            self.kc[i:i + 1, :, p:p + n, :] = k
            self.vc[i:i + 1, :, p:p + n, :] = v
            kk = self.kc[i:i + 1].repeat_interleave(H // KV, dim=1)
            vv = self.vc[i:i + 1].repeat_interleave(H // KV, dim=1)
            a = torch.softmax((q @ kk.transpose(-1, -2)) * HD ** -0.5 + mask, dim=-1) @ vv
            x = x + l.o(a.transpose(1, 2).reshape(1, n, H * HD))
            f = torch.relu(l.f1(l.n2(x)))
            x = x + l.f2(f * f)
        return x


def convert(layers, n, ctx):
    model = Stack(layers, ctx, 0 if n > 1 else ctx - 1).half().eval()
    model.n = n
    for p in model.parameters():
        p.data.normal_(0, 0.02)
    ex = (torch.zeros(1, n, D, dtype=torch.float16), torch.zeros(1, 1, n, ctx, dtype=torch.float16),
          torch.zeros(1, dtype=torch.int32))
    traced = torch.jit.trace(model, ex)
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=ex[0].shape, dtype=np.float16), ct.TensorType(name="mask", shape=ex[1].shape, dtype=np.float16),
                ct.TensorType(name="pos", shape=(1,), dtype=np.int32)],
        outputs=[ct.TensorType(name="y", dtype=np.float16)],
        states=[ct.StateType(ct.TensorType(shape=(layers, KV, ctx, HD), dtype=np.float16), name="kc"),
                ct.StateType(ct.TensorType(shape=(layers, KV, ctx, HD), dtype=np.float16), name="vc")],
        minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
    # 4-bit weights, as on the GPU path.
    import os
    if os.environ.get("PROBE_FP16"):
        return ml
    cfg = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int4", granularity="per_block", block_size=32))
    return ct.optimize.coreml.linear_quantize_weights(ml, cfg)


def timed(ml_path, unit, n, ctx, runs=5):
    m = ct.models.MLModel(str(ml_path), compute_units=unit)
    state = m.make_state()
    feed = {"x": np.zeros((1, n, D), np.float16), "mask": np.zeros((1, 1, n, ctx), np.float16),
            "pos": np.zeros((1,), np.int32)}
    m.predict(feed, state=state)
    t = time.time()
    for _ in range(runs):
        m.predict(feed, state=state)
    return (time.time() - t) / runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--prefill", type=int, default=512)
    ap.add_argument("--context", type=int, default=1024)
    args = ap.parse_args()
    out = Path(tempfile.mkdtemp())
    rows = []
    for n in (args.prefill, 1):
        ml = convert(args.layers, n, args.context)
        path = out / f"lm_{n}.mlpackage"
        ml.save(str(path))
        for name, unit in (("neural engine", ct.ComputeUnit.CPU_AND_NE), ("gpu", ct.ComputeUnit.CPU_AND_GPU)):
            s = timed(path, unit, n, args.context)
            per_layer = s / args.layers
            rows.append((n, name, s, per_layer * CFG["num_hidden_layers"]))
            print(f"{'prefill ' + str(n) if n > 1 else 'decode 1'} tokens on {name}: {s * 1000:.1f} ms for "
                  f"{args.layers} layers, about {per_layer * CFG['num_hidden_layers'] * 1000:.0f} ms for 28 layers", flush=True)
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
