"""Export the vision tower and projector of a converted checkpoint to Core ML.

    python export_vision_coreml.py Alpamayo2-Edge-QA-MLX-q4 [--patches 720] [--check frame.jpg]

Writes `<checkpoint>/vision.mlpackage`. The app compiles it on first load and runs it on
the Neural Engine when it can, leaving the GPU to the language model.

The Core ML model takes one image as
  patches    (N, 768)  float16  normalized 16x16 patches, in the 2x2-block order the
                                processor produces
  positions  (N, 1152) float16  the position embedding resized to the image's patch grid
                                (Cosmos3EdgeVisionEmbeddings.positions in Swift)
and returns
  features   (N/4, 2048) float16  one language-model token per 2x2 block.

N is fixed: 720 patches is the 320x576 (or 576x320) "full" frame drive mode uses. The
positions come in as an input, so one model serves both orientations. Other sizes stay on
the GPU path.

The vision weights must be unquantized (the default `--vision-bits 0` checkpoint).
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


def load_weights(folder: Path):
    weights = {}
    for file in sorted(glob.glob(str(folder / "*.safetensors"))):
        with safe_open(file, "pt") as handle:
            for key in handle.keys():
                if key.startswith(("vision_tower.", "projector.")):
                    weights[key] = handle.get_tensor(key)
    if any(key.endswith(".scales") for key in weights):
        raise SystemExit("The vision tower is quantized; export from a --vision-bits 0 checkpoint.")
    return weights


# A few tokens of the residual stream reach about 1100 from layer 9 on. On the Neural
# Engine (float16) that cost accuracy, so the stream is carried divided by STREAM_SCALE:
# the patch embedding, the positions and every branch that adds to the stream (out_proj,
# fc2) are scaled down. LayerNorm does not care about the scale of its input, so the
# output is unchanged up to LayerNorm's epsilon.
STREAM_SCALE = float(__import__("os").environ.get("STREAM_SCALE", "1"))


def scaled_norm(norm, x):
    return norm(x)


class Layer(nn.Module):
    def __init__(self, dim, hidden, heads, eps):
        super().__init__()
        self.heads = heads
        self.dim = dim
        self.layer_norm1 = nn.LayerNorm(dim, eps=eps)
        self.layer_norm2 = nn.LayerNorm(dim, eps=eps)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        # Shapes as constants: traced shape arithmetic does not convert.
        dim = self.dim
        head_dim = dim // self.heads
        h = scaled_norm(self.layer_norm1, x)
        q = self.q_proj(h).reshape(1, -1, self.heads, head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(1, -1, self.heads, head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(1, -1, self.heads, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(head_dim))
        attended = torch.matmul(torch.softmax(scores, dim=-1), v)
        x = x + self.out_proj(attended.transpose(1, 2).reshape(1, -1, dim))
        return x + self.fc2(F.gelu(self.fc1(scaled_norm(self.layer_norm2, x)), approximate="tanh"))


class Vision(nn.Module):
    def __init__(self, config):
        super().__init__()
        vision = config["vision_config"]
        dim = vision["hidden_size"]
        eps = vision.get("layer_norm_eps", 1e-6)
        self.merge = vision["spatial_merge_size"] ** 2
        self.patch_embedding = nn.Linear(vision["num_channels"] * vision["patch_size"] ** 2, dim)
        self.layers = nn.ModuleList(
            Layer(dim, vision["intermediate_size"], vision["num_attention_heads"], eps)
            for _ in range(vision["num_hidden_layers"]))
        self.post_layernorm = nn.LayerNorm(dim, eps=eps)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        projector_hidden = dim * self.merge
        text_hidden = config["text_config"]["hidden_size"]
        self.linear_fc1 = nn.Linear(dim * self.merge, config.get("projector_hidden_size", projector_hidden))
        self.linear_fc2 = nn.Linear(self.linear_fc1.out_features, text_hidden)

    def forward(self, patches, positions):
        x = (self.patch_embedding(patches) + positions * STREAM_SCALE).unsqueeze(0)
        for layer in self.layers:
            x = layer(x)
        x = scaled_norm(self.post_layernorm, x)[0]
        dim = self.patch_embedding.out_features
        grouped = self.norm(x.view(-1, self.merge, dim)).reshape(-1, self.merge * dim)
        return self.linear_fc2(F.gelu(self.linear_fc1(grouped)))

    def load(self, weights):
        own = {}
        for key, value in weights.items():
            name = key
            name = name.replace("vision_tower.embeddings.", "")
            name = name.replace("vision_tower.encoder.", "")
            name = name.replace("vision_tower.", "")
            name = name.replace("projector.", "")
            name = name.replace("self_attn.", "").replace("mlp.", "")
            if name == "position_embedding.weight":
                continue
            own[name] = value.float()
        missing, unexpected = self.load_state_dict(own, strict=False)
        if missing or unexpected:
            raise SystemExit(f"weight mismatch: missing {missing}, unexpected {unexpected}")
        with torch.no_grad():
            for linear in [self.patch_embedding] + [
                l for layer in self.layers for l in (layer.out_proj, layer.fc2)
            ]:
                linear.weight.mul_(STREAM_SCALE)
                linear.bias.mul_(STREAM_SCALE)


def resize_weights(source, target):
    """Bilinear antialiased resize rows, as cosmos3EdgeResizeWeights in Swift."""
    scale = source / target
    support = max(1.0, scale)
    out = np.zeros((target, source), np.float64)
    for row in range(target):
        center = (row + 0.5) * scale
        taps = np.maximum(0.0, 1.0 - np.abs(np.arange(source) + 0.5 - center) / support)
        out[row] = taps / taps.sum()
    return out


def positions(table, grid_h, grid_w, merge=2):
    """The position table resized to a grid, in 2x2-block order (Swift: positions(gridH:gridW:))."""
    side = int(round(math.sqrt(table.shape[0])))
    dim = table.shape[1]
    grid = table.reshape(side, side, dim)
    rows = np.einsum("hs,swd->hwd", resize_weights(side, grid_h), grid)
    full = np.einsum("wt,htd->hwd", resize_weights(side, grid_w), rows)
    full = full.reshape(grid_h // merge, merge, grid_w // merge, merge, dim).transpose(0, 2, 1, 3, 4)
    return full.reshape(grid_h * grid_w, dim)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--patches", type=int, default=720)
    parser.add_argument("--grid", default="20x36", help="grid used for the export check")
    parser.add_argument("--check", help="a frame to compare Core ML with the MLX reference on")
    args = parser.parse_args()

    import coremltools as ct

    folder = Path(args.checkpoint)
    config = json.loads((folder / "config.json").read_text())
    weights = load_weights(folder)
    model = Vision(config).eval()
    model.load(weights)
    table = weights["vision_tower.embeddings.position_embedding.weight"].float().numpy()
    grid_h, grid_w = (int(x) for x in args.grid.split("x"))
    assert grid_h * grid_w == args.patches

    patch_dim = model.patch_embedding.in_features
    example = (
        torch.zeros(args.patches, patch_dim),
        torch.from_numpy(positions(table, grid_h, grid_w)).float(),
    )
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="patches", shape=(args.patches, patch_dim), dtype=np.float16),
            ct.TensorType(name="positions", shape=(args.patches, table.shape[1]), dtype=np.float16),
        ],
        outputs=[ct.TensorType(name="features", dtype=np.float16)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )
    mlmodel.short_description = "Cosmos 3 Edge vision tower and projector, one image of %d patches" % args.patches
    out = folder / "vision.mlpackage"
    mlmodel.save(str(out))
    print("wrote", out)

    if args.check:
        check(folder, model, table, args.check, out, grid_h, grid_w)


def check(folder, model, table, image_path, package, grid_h, grid_w):
    """Compares Core ML (float16, Neural Engine) and PyTorch float32 features on a frame."""
    import coremltools as ct
    from PIL import Image

    import cosmos3_edge_reference as reference

    assets = json.loads((folder / "preprocessor_config.json").read_text())
    settings = {k: assets[k] for k in ("patch_size", "merge_size", "image_mean", "image_std")}
    settings.update(min_pixels=163_840, max_pixels=196_608)
    patches, grid = reference.preprocess_image(Image.open(image_path), settings)
    patches = np.array(patches, dtype=np.float32)
    pos = positions(table, grid[1], grid[2]).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(patches), torch.from_numpy(pos)).numpy()
    for units in (ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_GPU, ct.ComputeUnit.CPU_AND_NE):
        compiled = ct.models.MLModel(str(package), compute_units=units)
        got = compiled.predict({"patches": patches.astype(np.float16), "positions": pos.astype(np.float16)})["features"]
        got = got.astype(np.float32)
        cos = (got * expected).sum(-1) / (np.linalg.norm(got, axis=-1) * np.linalg.norm(expected, axis=-1))
        rel = np.linalg.norm(got - expected) / np.linalg.norm(expected)
        print(f"{units}: grid {grid}, cosine min {cos.min():.5f} mean {cos.mean():.5f}, relative error {rel:.4f}")


if __name__ == "__main__":
    main()
