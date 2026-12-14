"""Small MLX reference implementation of the Cosmos 3 Edge backbone for scene Q&A.

This file mirrors the Swift port in ``Sources/Cosmos3EdgeMLX`` step by step: the same
module names, the same image preprocessing, the same position ids and the same decode
loop. The converter uses it to record reference outputs for the iOS self-test, and
``tests/compare_with_transformers.py`` checks it against the official Transformers
implementation.

It only does what scene Q&A needs: images and text in, text out, batch size one.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# --------------------------------------------------------------------------------------
# Image preprocessing
# --------------------------------------------------------------------------------------


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> Tuple[int, int]:
    """Target size: multiples of ``factor`` with an area between the pixel bounds."""
    if height < factor or width < factor:
        scale = max(factor / height, factor / width)
        height, width = int(height * scale), int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio must be below 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def patchify(rgb: np.ndarray, patch: int, merge: int, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """uint8 (H, W, 3) -> float32 (H/patch * W/patch, patch * patch * 3).

    Patches are ordered by 2x2 block (block row, block column, then the row and column
    inside the block); values inside a patch are ordered row, column, channel.
    """
    height, width, channels = rgb.shape
    gh, gw = height // patch, width // patch
    image = rgb.astype(np.float32) * np.float32(1.0 / 255.0)
    image = (image - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    blocks = image.reshape(gh // merge, merge, patch, gw // merge, merge, patch, channels)
    blocks = blocks.transpose(0, 3, 1, 4, 2, 5, 6)
    return np.ascontiguousarray(blocks.reshape(gh * gw, patch * patch * channels))


def preprocess_image(image, settings: dict) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """PIL image -> (patches, (1, grid_h, grid_w))."""
    from PIL import Image

    patch, merge = settings["patch_size"], settings["merge_size"]
    image = image.convert("RGB")
    height, width = smart_resize(
        image.height, image.width, patch * merge, settings["min_pixels"], settings["max_pixels"]
    )
    if (image.height, image.width) != (height, width):
        image = image.resize((width, height), resample=Image.Resampling.BICUBIC)
    rgb = np.asarray(image, dtype=np.uint8)
    patches = patchify(rgb, patch, merge, settings["image_mean"], settings["image_std"])
    return patches, (1, height // patch, width // patch)


# --------------------------------------------------------------------------------------
# Positions
# --------------------------------------------------------------------------------------


def mrope_positions(
    tokens: Sequence[int], grids: Sequence[Tuple[int, int, int]], image_token_id: int, merge: int, start: int = 0
) -> Tuple[np.ndarray, int]:
    """Three position ids (time, height, width) per token, and the next free position.

    Text tokens advance all three ids together. An image occupies a ``rows x cols`` grid:
    its time id stays at the image's start position, the height and width ids count rows
    and columns from it, and the next token continues after ``max(rows, cols)``.
    """
    positions = np.zeros((3, len(tokens)), dtype=np.int32)
    current = start
    index = 0
    grid_index = 0
    while index < len(tokens):
        if tokens[index] != image_token_id:
            positions[:, index] = current
            current += 1
            index += 1
            continue
        run = index
        while run < len(tokens) and tokens[run] == image_token_id:
            run += 1
        if grid_index >= len(grids):
            raise ValueError("more image placeholders than images")
        _, grid_h, grid_w = grids[grid_index]
        grid_index += 1
        rows, cols = grid_h // merge, grid_w // merge
        if rows * cols != run - index:
            raise ValueError(f"image has {rows * cols} tokens but the prompt reserves {run - index}")
        for r in range(rows):
            for c in range(cols):
                positions[:, index + r * cols + c] = (current, current + r, current + c)
        current += max(rows, cols)
        index = run
    if grid_index != len(grids):
        raise ValueError("more images than image placeholders")
    return positions, current


# --------------------------------------------------------------------------------------
# Vision tower
# --------------------------------------------------------------------------------------


def antialias_weights(src: int, dst: int) -> np.ndarray:
    """Rows of a (dst, src) matrix: bilinear resize with antialiasing, as in PyTorch."""
    scale = src / dst
    support = max(1.0, scale)
    centers = (np.arange(dst, dtype=np.float64) + 0.5) * scale
    taps = np.arange(src, dtype=np.float64) + 0.5
    weights = np.maximum(0.0, 1.0 - np.abs(taps[None, :] - centers[:, None]) / support)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights.astype(np.float32)


class VisionEmbeddings(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.side = int(round(cfg["num_patches"] ** 0.5))
        self.merge = cfg["spatial_merge_size"]
        self.patch_embedding = nn.Linear(cfg["num_channels"] * cfg["patch_size"] ** 2, cfg["hidden_size"])
        self.position_embedding = nn.Embedding(cfg["num_patches"], cfg["hidden_size"])

    def positions(self, grid_h: int, grid_w: int) -> mx.array:
        table = self.position_embedding.weight
        dim = table.shape[-1]
        grid = table.astype(mx.float32).reshape(self.side, self.side, dim)
        w_h = mx.array(antialias_weights(self.side, grid_h))
        w_w = mx.array(antialias_weights(self.side, grid_w))
        rows = (w_h @ grid.reshape(self.side, self.side * dim)).reshape(grid_h, self.side, dim)
        resized = mx.matmul(w_w, rows)  # (grid_h, grid_w, dim)
        m = self.merge
        resized = resized.reshape(grid_h // m, m, grid_w // m, m, dim).transpose(0, 2, 1, 3, 4)
        return resized.reshape(grid_h * grid_w, dim).astype(table.dtype)

    def __call__(self, patches: mx.array, grid_h: int, grid_w: int) -> mx.array:
        dtype = self.position_embedding.weight.dtype
        return self.patch_embedding(patches.astype(dtype)) + self.positions(grid_h, grid_w)


class VisionAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["hidden_size"]
        self.heads = cfg["num_attention_heads"]
        self.scale = (dim // self.heads) ** -0.5
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def __call__(self, x: mx.array) -> mx.array:
        b, n, dim = x.shape
        shape = (b, n, self.heads, dim // self.heads)
        q = self.q_proj(x).reshape(shape).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(shape).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(shape).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=None)
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(b, n, dim))


class VisionMLP(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.fc1 = nn.Linear(cfg["hidden_size"], cfg["intermediate_size"])
        self.fc2 = nn.Linear(cfg["intermediate_size"], cfg["hidden_size"])

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu_approx(self.fc1(x)))


class VisionLayer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"])
        self.self_attn = VisionAttention(cfg)
        self.layer_norm2 = nn.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"])
        self.mlp = VisionMLP(cfg)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class VisionEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.layers = [VisionLayer(cfg) for _ in range(cfg["num_hidden_layers"])]


class VisionTower(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.embeddings = VisionEmbeddings(cfg)
        self.encoder = VisionEncoder(cfg)
        self.post_layernorm = nn.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"])

    def __call__(self, patches: mx.array, grid_h: int, grid_w: int) -> mx.array:
        """One image: (grid_h * grid_w, patch_dim) -> (1, grid_h * grid_w, hidden)."""
        x = self.embeddings(patches, grid_h, grid_w)[None]
        for layer in self.encoder.layers:
            x = layer(x)
        return self.post_layernorm(x)


class Projector(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        vision = cfg["vision_config"]
        self.group = vision["spatial_merge_size"] ** 2
        self.width = vision["hidden_size"]
        self.norm = nn.LayerNorm(self.width, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.width * self.group, cfg["projector_hidden_size"])
        self.linear_fc2 = nn.Linear(cfg["projector_hidden_size"], cfg["text_config"]["hidden_size"])

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(x.reshape(-1, self.group, self.width)).reshape(-1, self.group * self.width)
        return self.linear_fc2(nn.gelu(self.linear_fc1(x)))


# --------------------------------------------------------------------------------------
# Language model
# --------------------------------------------------------------------------------------


class Rotary:
    """Interleaved multimodal rotary embedding: each frequency reads one of the 3 position ids."""

    def __init__(self, cfg: dict):
        dim = cfg["head_dim"]
        half = dim // 2
        self.inv_freq = 1.0 / (float(cfg["rope_theta"]) ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
        axis = np.zeros((half,), dtype=np.int32)
        sections = cfg.get("mrope_section", [24, 20, 20])
        for which, offset in ((1, 1), (2, 2)):
            axis[offset : min(sections[which] * 3, half) : 3] = which
        self.axis = axis

    def __call__(self, position_ids: np.ndarray, dtype) -> Tuple[mx.array, mx.array]:
        # position_ids: (3, length) -> angles (1, length, head_dim)
        selected = position_ids[self.axis, :].T.astype(np.float32)  # (length, half)
        angles = selected * self.inv_freq[None, :]
        angles = np.concatenate([angles, angles], axis=-1)[None]
        return mx.array(np.cos(angles)).astype(dtype), mx.array(np.sin(angles)).astype(dtype)


def rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


class KVCache:
    def __init__(self):
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset = 0

    def update(self, keys: mx.array, values: mx.array) -> Tuple[mx.array, mx.array]:
        if self.keys is not None:
            keys = mx.concatenate([self.keys, keys], axis=2)
            values = mx.concatenate([self.values, values], axis=2)
        self.keys, self.values = keys, values
        self.offset = keys.shape[2]
        return keys, values


class Attention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim, self.head_dim = cfg["hidden_size"], cfg["head_dim"]
        self.heads, self.kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, dim, bias=False)

    def __call__(self, x, cos, sin, mask, cache: Optional[KVCache]):
        b, n, _ = x.shape
        q = self.q_proj(x).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, n, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, n, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        cos, sin = cos[:, None], sin[:, None]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if cache is not None:
            k, v = cache.update(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, n, -1))


class MLP(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.fc1 = nn.Linear(cfg["hidden_size"], cfg["intermediate_size"], bias=False)
        self.fc2 = nn.Linear(cfg["intermediate_size"], cfg["hidden_size"], bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.relu(self.fc1(x))
        return self.fc2(h * h)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])
        self.post_attention_layernorm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])

    def __call__(self, x, cos, sin, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class TextModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = [DecoderLayer(cfg) for _ in range(cfg["num_hidden_layers"])]
        self.norm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])


class LanguageModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.model = TextModel(cfg)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)
        self._rotary = Rotary(cfg)

    def hidden(self, embeddings: mx.array, position_ids: np.ndarray, cache: Optional[List[KVCache]]) -> mx.array:
        length = embeddings.shape[1]
        cos, sin = self._rotary(position_ids, embeddings.dtype)
        offset = cache[0].offset if cache is not None else 0
        if length == 1:
            mask = None
        elif offset == 0:
            mask = "causal"
        else:
            # New tokens see everything cached, and each other causally.
            rows = np.arange(length)[:, None] + offset
            cols = np.arange(offset + length)[None, :]
            mask = mx.array(np.where(cols > rows, -1e9, 0.0).astype(np.float32)).astype(embeddings.dtype)
        x = embeddings
        for index, layer in enumerate(self.model.layers):
            x = layer(x, cos, sin, mask, cache[index] if cache is not None else None)
        return self.model.norm(x)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------


class Cosmos3EdgeQA(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.vision_tower = VisionTower(config["vision_config"])
        self.projector = Projector(config)
        self.language_model = LanguageModel(config["text_config"])
        self._config = config
        suppress = np.zeros((config["vocab_size"],), dtype=np.float32)
        for start, end in config.get("suppress_token_ranges", []):
            suppress[start:end] = -1e9
        self._suppress = mx.array(suppress)

    @property
    def config(self) -> dict:
        return self._config

    def new_cache(self) -> List[KVCache]:
        return [KVCache() for _ in self.language_model.model.layers]

    def image_features(self, patches: mx.array, grids: Sequence[Tuple[int, int, int]]) -> mx.array:
        features = []
        offset = 0
        for _, grid_h, grid_w in grids:
            count = grid_h * grid_w
            hidden = self.vision_tower(patches[offset : offset + count], grid_h, grid_w)
            features.append(self.projector(hidden))
            offset += count
        if offset != patches.shape[0]:
            raise ValueError("patch count does not match the image grids")
        return mx.concatenate(features, axis=0)

    def prefill(
        self, tokens: Sequence[int], patches, grids, cache: List[KVCache], delta: int = 0
    ) -> Tuple[mx.array, int]:
        """Run a prompt. Returns next-token logits and the position delta for decoding.

        The delta is how far positions run ahead of the token count: images take fewer
        positions than tokens. The next token sits at ``cache offset + delta``. Pass the
        delta of the previous call when continuing on a warm cache.
        """
        cfg = self._config
        image_id = cfg["image_token_id"]
        merge = cfg["vision_config"]["spatial_merge_size"]
        offset = cache[0].offset
        start = offset + delta
        embeddings = self.language_model.model.embed_tokens(mx.array([list(tokens)], dtype=mx.int32))
        if patches is not None and len(grids) > 0:
            features = self.image_features(mx.array(patches), grids).astype(embeddings.dtype)
            where = [i for i, token in enumerate(tokens) if token == image_id]
            if len(where) != features.shape[0]:
                raise ValueError(f"{features.shape[0]} image features for {len(where)} image tokens")
            embeddings[0, mx.array(where, dtype=mx.int32)] = features
        positions, next_position = mrope_positions(tokens, grids, image_id, merge, start=start)
        hidden = self.language_model.hidden(embeddings, positions, cache)
        return self.logits(hidden[:, -1:, :]), next_position - (offset + len(tokens))

    def step(self, token: int, delta: int, cache: List[KVCache]) -> mx.array:
        position = cache[0].offset + delta
        embeddings = self.language_model.model.embed_tokens(mx.array([[token]], dtype=mx.int32))
        positions = np.full((3, 1), position, dtype=np.int32)
        return self.logits(self.language_model.hidden(embeddings, positions, cache))

    def logits(self, hidden: mx.array) -> mx.array:
        return self.language_model.lm_head(hidden).astype(mx.float32) + self._suppress

    def generate(self, tokens: Sequence[int], patches, grids, max_tokens: int, stop_at_eos: bool = True) -> List[int]:
        stop = set(self._config.get("eos_token_id", [])) if stop_at_eos else set()
        cache = self.new_cache()
        logits, delta = self.prefill(tokens, patches, grids, cache)
        out: List[int] = []
        for _ in range(max_tokens):
            token = int(mx.argmax(logits[0, -1]).item())
            if token in stop:
                break
            out.append(token)
            logits = self.step(token, delta, cache)
        return out


def load(model_dir) -> Cosmos3EdgeQA:
    """Load a checkpoint written by convert_alpamayo2_edge_qa.py."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    text = config["text_config"]
    rope = text.get("rope_parameters") or {}
    text.setdefault("rope_theta", rope.get("rope_theta", 1e8))
    text.setdefault("mrope_section", rope.get("mrope_section", [24, 20, 20]))
    eos = config.get("eos_token_id", 11)
    config["eos_token_id"] = [eos] if isinstance(eos, int) else list(eos)

    model = Cosmos3EdgeQA(config)
    weights: Dict[str, mx.array] = {}
    for file in sorted(model_dir.glob("*.safetensors")):
        weights.update(mx.load(str(file)))

    quantization = config.get("quantization")
    if quantization:
        def predicate(path: str, module: nn.Module):
            if not hasattr(module, "to_quantized") or f"{path}.scales" not in weights:
                return False
            override = quantization.get(path)
            if isinstance(override, dict):
                return {"group_size": override["group_size"], "bits": override["bits"]}
            return True

        nn.quantize(
            model,
            group_size=quantization["group_size"],
            bits=quantization["bits"],
            class_predicate=predicate,
        )
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()
    return model
