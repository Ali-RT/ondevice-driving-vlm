"""Neural Engine speed probe without a KV cache (the stateful probe in ane_lm_probe.py does
not compile for the Neural Engine yet). python ane_lm_probe_stateless.py <layers> <tokens> [pal]
Results on the M-series Mac, 4-bit palettized: 512-token prefill about 229 ms for 28 layers on
the Neural Engine (328 ms GPU), one token about 16 ms (66 ms GPU), lm_head and cache excluded."""
import sys, time, json, tempfile
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, coremltools as ct
import ane_lm_probe as P
L, N = int(sys.argv[1]), int(sys.argv[2])
class S(nn.Module):
    def __init__(s):
        super().__init__(); s.layers = nn.ModuleList([P.Layer() for _ in range(L)])
    def forward(s, x, mask):
        H, KV, HD = P.H, P.KV, P.HD
        for l in s.layers:
            h = l.n1(x)
            q = l.q(h).view(1, N, H, HD).transpose(1, 2)
            k = l.k(h).view(1, N, KV, HD).transpose(1, 2).repeat_interleave(H // KV, dim=1)
            v = l.v(h).view(1, N, KV, HD).transpose(1, 2).repeat_interleave(H // KV, dim=1)
            a = torch.softmax((q @ k.transpose(-1, -2)) * HD ** -0.5 + mask, dim=-1) @ v
            x = x + l.o(a.transpose(1, 2).reshape(1, N, H * HD))
            f = torch.relu(l.f1(l.n2(x))); x = x + l.f2(f * f)
        return x
m = S().half().eval()
for p in m.parameters(): p.data.normal_(0, 0.02)
ex = (torch.zeros(1, N, P.D, dtype=torch.float16), torch.zeros(1, 1, N, N, dtype=torch.float16))
ml = ct.convert(torch.jit.trace(m, ex), inputs=[ct.TensorType(name="x", shape=ex[0].shape, dtype=np.float16), ct.TensorType(name="mask", shape=ex[1].shape, dtype=np.float16)],
                outputs=[ct.TensorType(name="y", dtype=np.float16)], minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
if len(sys.argv) > 3:
    cfg = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpPalettizerConfig(nbits=4, mode="kmeans", granularity="per_grouped_channel", group_size=16))
    ml = ct.optimize.coreml.palettize_weights(ml, cfg)
path = tempfile.mkdtemp() + "/m.mlpackage"; ml.save(path)
feed = {"x": np.zeros((1, N, P.D), np.float16), "mask": np.zeros((1, 1, N, N), np.float16)}
for name, unit in (("ane", ct.ComputeUnit.CPU_AND_NE), ("gpu", ct.ComputeUnit.CPU_AND_GPU)):
    try:
        mm = ct.models.MLModel(path, compute_units=unit); mm.predict(feed)
        t = time.time(); [mm.predict(feed) for _ in range(5)]; s = (time.time() - t) / 5
        print(f"RESULT {name} layers={L} n={N} {'pal4' if len(sys.argv)>3 else 'fp16'}: {s*1000:.1f} ms, 28 layers ~{s/L*28*1000:.0f} ms", flush=True)
    except Exception as e:
        print("RESULT", name, "failed", str(e)[:120])
