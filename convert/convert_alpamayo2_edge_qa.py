#!/usr/bin/env python3
"""Convert NVIDIA Alpamayo 2 Edge into a quantized, Q&A-only MLX checkpoint for iPhone.

What it does
------------
1. Reads an Alpamayo 2 Edge checkpoint (NVIDIA's BF16 release, or an MLX conversion of it).
2. Drops everything scene Q&A does not need: the diffusion action expert and the
   trajectory-generation weights. What is left is the Cosmos 3 Edge vision-language
   backbone (SigLIP2 vision tower + projector + language model).
3. Quantizes the language model (4-bit by default). The vision tower and the projector
   stay in BF16 unless you ask otherwise.
4. Pre-tokenizes the Q&A prompt with the reference tokenizer, so the iOS app only has
   to tokenize the question text.
5. Writes a self-test description so the iOS app can check its own port against Python.

Run it on an Apple Silicon Mac:

    python convert_alpamayo2_edge_qa.py --src nvidia/Alpamayo2-Edge --out Alpamayo2-Edge-QA-MLX-q4

After writing, the script reloads the checkpoint with the small reference implementation
in ``cosmos3_edge_reference.py`` and records the tokens it generates, which the iOS app's
self-test compares against. Add ``--image photo.jpg`` to also ask a question about one of
your own photos on the Mac.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

FORMAT_VERSION = 1

DEFAULT_SYSTEM_PROMPT = "You are a driving assistant that generates safe and accurate actions."
CAMERA_PREFIX = "Front camera: "
CLOSED_THINKING = "<think></think>"
MAX_IMAGES = 8
SELFTEST_GRID = (1, 16, 24)  # t, h, w in 16-pixel patches -> 96 image tokens
SELFTEST_QUESTION = "What hazards are visible ahead?"
SELFTEST_TOKENS = 24
# A second self-test with consecutive frames, as the live camera mode sends them.
SELFTEST_FRAMES = 4
SELFTEST_FRAME_STEP = 53  # each frame shifts the deterministic pattern by this much
# Answers differently for one and four frames, so it catches a port that drops frames.
SELFTEST_MULTIFRAME_QUESTION = "Describe the scene."

# Weights that only the trajectory generator uses. The backbone ignores them.
# The list of names is adapted from the mlx-vla project (MIT, see NOTICE.md).
_DROPPED_KEY_RE = re.compile(
    r"^(?:vlm\.)?(?:model\.language_model\.)?(?:"
    r"action_modality_embed$|"
    r"action_proj_(?:in|out)\.(?:bias|fc)\.weight$|"
    r"time_embedder\.|"
    r"proj_(?:in|out)\.|"
    r"norm_moe_gen\.|"
    r"layers\.\d+\.input_layernorm_moe_gen\.|"
    r"layers\.\d+\.post_attention_layernorm_moe_gen\.|"
    r"layers\.\d+\.mlp_moe_gen\.|"
    r"layers\.\d+\.self_attn\.(?:add_[qkv]_proj|to_add_out|norm_added_[qk]|k_norm_und_for_gen)\."
    r")"
)

TEXT_DEFAULTS = {
    "model_type": "cosmos3_edge_text",
    "vocab_size": 135168,
    "hidden_size": 2048,
    "intermediate_size": 9216,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "max_position_embeddings": 131072,
    "rms_norm_eps": 1e-5,
    "hidden_act": "relu2",
    "attention_bias": False,
    "mlp_bias": False,
    "tie_word_embeddings": False,
    "rope_theta": 100_000_000.0,
    "pad_token_id": 0,
    "bos_token_id": 1,
}
VISION_DEFAULTS = {
    "model_type": "cosmos3_edge_vision",
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_hidden_layers": 27,
    "num_attention_heads": 16,
    "num_channels": 3,
    "num_patches": 256,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "layer_norm_eps": 1e-6,
    "hidden_act": "gelu_pytorch_tanh",
}
TOP_DEFAULTS = {
    "projector_hidden_size": 11520,
    "image_token_id": 19,
    "video_token_id": 18,
    "vision_start_token_id": 20,
    "vision_end_token_id": 21,
}
TRAJ_DEFAULTS = {"history_id0": 131072, "future_id0": 132072, "future_start": 135084}


class ConversionError(RuntimeError):
    pass


def log(message: str) -> None:
    print(message, flush=True)


# --------------------------------------------------------------------------------------
# Source checkpoint
# --------------------------------------------------------------------------------------


def resolve_source(src: str, revision: Optional[str]) -> Path:
    path = Path(src).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    log(f"Downloading {src} from Hugging Face (weights are several GB) ...")
    return Path(
        snapshot_download(
            src,
            revision=revision,
            allow_patterns=[
                "*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "LICENSE*", "NOTICE*",
            ],
        )
    )


def weight_files(src_dir: Path) -> List[Path]:
    index = src_dir / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        files = [src_dir / name for name in names]
    else:
        files = sorted(src_dir.glob("model*.safetensors")) or sorted(src_dir.glob("*.safetensors"))
    if not files:
        raise ConversionError(f"No .safetensors weight files found in {src_dir}")
    return files


def map_key(key: str) -> Optional[str]:
    """Map a source tensor name to the Q&A checkpoint's name, or None to drop it."""
    if _DROPPED_KEY_RE.match(key) or key.startswith("expert."):
        return None
    if key.startswith("vlm."):
        key = key[len("vlm.") :]
    if key.startswith("model.language_model."):
        return "language_model.model." + key[len("model.language_model.") :]
    if key.startswith("model.visual."):
        return "vision_tower." + key[len("model.visual.") :]
    if key.startswith("model.projector."):
        return "projector." + key[len("model.projector.") :]
    if key.startswith("lm_head."):
        return "language_model." + key
    return key


def load_source_weights(files: List[Path]) -> Tuple[Dict[str, mx.array], int]:
    weights: Dict[str, mx.array] = {}
    dropped = 0
    for file in files:
        for key, value in mx.load(str(file)).items():
            mapped = map_key(key)
            if mapped is None:
                dropped += 1
                continue
            if mapped in weights:
                raise ConversionError(f"Two source tensors map to {mapped}")
            weights[mapped] = value
    return weights, dropped


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


def pick_configs(source_config: dict) -> Tuple[dict, dict, dict]:
    base = source_config.get("vlm_config")
    if not isinstance(base, dict):
        base = source_config
    text = dict(base.get("text_config") or source_config.get("text_config") or {})
    vision = dict(base.get("vision_config") or source_config.get("vision_config") or {})
    top = {}
    for key, default in TOP_DEFAULTS.items():
        top[key] = base.get(key, source_config.get(key, default))
    return text, vision, top


def layer_count(weights: Dict[str, mx.array], pattern: str) -> int:
    regex = re.compile(pattern)
    indices = {int(m.group(1)) for m in map(regex.match, weights) if m}
    if not indices:
        raise ConversionError(f"No tensors match {pattern}; is this an Alpamayo 2 Edge checkpoint?")
    if indices != set(range(len(indices))):
        raise ConversionError(f"Layer indices for {pattern} are not contiguous")
    return len(indices)


def need(weights: Dict[str, mx.array], key: str) -> mx.array:
    if key not in weights:
        near = sorted(k for k in weights if k.split(".")[0] == key.split(".")[0])[:8]
        raise ConversionError(f"Expected tensor {key} is missing. Similar names found: {near}")
    return weights[key]


def build_config(source_config: dict, weights: Dict[str, mx.array]) -> dict:
    """Fill in the backbone configuration and cross-check it against tensor shapes."""
    text_src, vision_src, top = pick_configs(source_config)
    text = {**TEXT_DEFAULTS, **{k: v for k, v in text_src.items() if v is not None}}
    vision = {**VISION_DEFAULTS, **{k: v for k, v in vision_src.items() if v is not None}}

    rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
    if isinstance(rope, dict) and "rope_theta" in rope:
        text["rope_theta"] = float(rope["rope_theta"])
    text["mrope_section"] = list((rope or {}).get("mrope_section", [24, 20, 20]))
    text["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": float(text["rope_theta"]),
        "mrope_section": text["mrope_section"],
    }
    text.pop("rope_scaling", None)

    # Shapes are the ground truth. Quantized sources store packed weights, so only read
    # shapes from tensors that are never quantized, or from scales (one row per output).
    embed = need(weights, "language_model.model.embed_tokens.weight")
    quantized_source = "language_model.model.embed_tokens.scales" in weights
    derived_text = {
        "vocab_size": embed.shape[0],
        "hidden_size": need(weights, "language_model.model.norm.weight").shape[0],
        "num_hidden_layers": layer_count(weights, r"language_model\.model\.layers\.(\d+)\."),
        "intermediate_size": need(weights, "language_model.model.layers.0.mlp.fc1.weight").shape[0],
    }
    head_dim = int(text["head_dim"])
    derived_text["num_attention_heads"] = (
        need(weights, "language_model.model.layers.0.self_attn.q_proj.weight").shape[0] // head_dim
    )
    derived_text["num_key_value_heads"] = (
        need(weights, "language_model.model.layers.0.self_attn.k_proj.weight").shape[0] // head_dim
    )
    patch = need(weights, "vision_tower.embeddings.patch_embedding.weight")
    if patch.ndim != 2:
        raise ConversionError(
            f"vision patch embedding has shape {patch.shape}; expected a 2-D linear weight"
        )
    derived_vision = {
        "hidden_size": need(weights, "vision_tower.post_layernorm.weight").shape[0],
        "num_hidden_layers": layer_count(weights, r"vision_tower\.encoder\.layers\.(\d+)\."),
        "intermediate_size": need(weights, "vision_tower.encoder.layers.0.mlp.fc1.bias").shape[0],
        "num_patches": need(weights, "vision_tower.embeddings.position_embedding.weight").shape[0],
    }
    derived_top = {
        "projector_hidden_size": need(weights, "projector.linear_fc1.bias").shape[0],
    }

    for name, section, derived in (
        ("text_config", text, derived_text),
        ("vision_config", vision, derived_vision),
        ("config", top, derived_top),
    ):
        for key, value in derived.items():
            if section.get(key) != value:
                log(f"  note: {name}.{key} = {section.get(key)} in config, {value} in weights; using {value}")
                section[key] = value

    patch_dim = vision["num_channels"] * vision["patch_size"] ** 2
    if not quantized_source and patch.shape[1] != patch_dim:
        raise ConversionError(f"patch embedding expects {patch.shape[1]} inputs, config implies {patch_dim}")
    if text["tie_word_embeddings"]:
        raise ConversionError("tied word embeddings are not supported by this converter")
    if text["hidden_act"] != "relu2":
        log(f"  note: language model activation is {text['hidden_act']!r}; the iOS port expects 'relu2'")

    traj_ids = {**TRAJ_DEFAULTS, **(source_config.get("traj_ids") or {})}
    history_vocab = int(source_config.get("history_vocab_size", 1000))
    future_vocab = int(source_config.get("future_vocab_size", 3000))
    eos = source_config.get("eos_token_id", text.get("eos_token_id", 11))
    eos = [eos] if isinstance(eos, int) else list(eos or [11])
    if "suppress_token_ranges" in source_config:
        # The source was written by this converter: keep what it recorded.
        suppress = [[int(a), int(b)] for a, b in source_config["suppress_token_ranges"]]
        eos = list(dict.fromkeys(map(int, eos)))
    else:
        suppress = [
            [int(traj_ids["history_id0"]), int(traj_ids["history_id0"]) + history_vocab],
            [int(traj_ids["future_id0"]), int(traj_ids["future_id0"]) + future_vocab],
        ]
        # An answer can also end at the trajectory anchor instead of the text end token.
        eos = list(dict.fromkeys([*map(int, eos), int(traj_ids["future_start"])]))
    for start, end in suppress:
        if not 0 <= start < end <= text["vocab_size"]:
            raise ConversionError(f"trajectory token range {start}..{end} is outside the vocabulary")
    text["eos_token_id"] = eos

    return {
        "model_type": "cosmos3_edge",
        "text_config": text,
        "vision_config": vision,
        **top,
        "vocab_size": text["vocab_size"],
        "tie_word_embeddings": False,
        "eos_token_id": eos,
        "suppress_token_ranges": suppress,
    }


def expected_keys(config: dict) -> set:
    keys = set()
    vision = config["vision_config"]
    text = config["text_config"]
    keys |= {
        "vision_tower.embeddings.patch_embedding.weight",
        "vision_tower.embeddings.patch_embedding.bias",
        "vision_tower.embeddings.position_embedding.weight",
        "vision_tower.post_layernorm.weight",
        "vision_tower.post_layernorm.bias",
        "projector.norm.weight",
        "projector.norm.bias",
        "projector.linear_fc1.weight",
        "projector.linear_fc1.bias",
        "projector.linear_fc2.weight",
        "projector.linear_fc2.bias",
        "language_model.model.embed_tokens.weight",
        "language_model.model.norm.weight",
        "language_model.lm_head.weight",
    }
    for i in range(vision["num_hidden_layers"]):
        base = f"vision_tower.encoder.layers.{i}."
        for norm in ("layer_norm1", "layer_norm2"):
            keys |= {base + f"{norm}.weight", base + f"{norm}.bias"}
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            keys |= {base + f"self_attn.{proj}.weight", base + f"self_attn.{proj}.bias"}
        for fc in ("fc1", "fc2"):
            keys |= {base + f"mlp.{fc}.weight", base + f"mlp.{fc}.bias"}
    for i in range(text["num_hidden_layers"]):
        base = f"language_model.model.layers.{i}."
        keys |= {base + "input_layernorm.weight", base + "post_attention_layernorm.weight"}
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            keys.add(base + f"self_attn.{proj}.weight")
        for fc in ("fc1", "fc2"):
            keys.add(base + f"mlp.{fc}.weight")
    return keys


def check_keys(weights: Dict[str, mx.array], config: dict, drop_unknown: bool) -> None:
    expected = expected_keys(config)
    present = {k for k in weights if not k.endswith((".scales", ".biases"))}
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    if missing:
        raise ConversionError(
            f"{len(missing)} expected tensors are missing, e.g. {missing[:6]}. "
            "The checkpoint layout differs from what the iOS port implements."
        )
    if extra:
        if not drop_unknown:
            raise ConversionError(
                f"{len(extra)} tensors are not part of the Q&A backbone, e.g. {extra[:8]}. "
                "If they are safe to discard, re-run with --drop-unknown."
            )
        log(f"  dropping {len(extra)} unrecognized tensors, e.g. {extra[:4]}")
        for key in extra:
            weights.pop(key, None)
            if key.endswith(".weight"):
                base = key[: -len(".weight")]
                weights.pop(base + ".scales", None)
                weights.pop(base + ".biases", None)


# --------------------------------------------------------------------------------------
# Quantization
# --------------------------------------------------------------------------------------


def plan_bits(key: str, value: mx.array, args) -> Optional[int]:
    """Bits for a tensor, or None to leave it in floating point."""
    if not key.endswith(".weight") or value.ndim != 2:
        return None
    if key.startswith("language_model."):
        return args.bits or None
    if key == "vision_tower.embeddings.patch_embedding.weight":
        return None
    if key == "vision_tower.embeddings.position_embedding.weight":
        return None
    if key.startswith("vision_tower.") or key.startswith("projector."):
        return args.vision_bits or None
    return None


def merge_lora(weights: Dict[str, mx.array], adapter: Path) -> None:
    """Adds a LoRA adapter from tools/drive-replay/finetune_headsup.py to the full-precision
    attention weights, before quantizing: merging after quantizing loses the small change
    to the 4-bit rounding."""
    meta = json.loads(adapter.with_suffix(".json").read_text())
    scale = meta["alpha"] / meta["rank"]
    lora = mx.load(str(adapter))
    merged = 0
    for name in list(lora):
        if not name.endswith(".lora_a"):
            continue
        _, layer, proj, _ = name.split(".")
        key = f"language_model.model.layers.{layer}.self_attn.{proj}.weight"
        if key not in weights:
            raise ConversionError(f"adapter layer {key} is not in the checkpoint")
        a, b = lora[name], lora[name[: -len("lora_a")] + "lora_b"]
        w = weights[key]
        weights[key] = (w.astype(mx.float32) + scale * (a @ b).T).astype(w.dtype)
        merged += 1
    log(f"  merged {merged} adapter layers from {adapter.name}")


def quantize_weights(weights: Dict[str, mx.array], args) -> Tuple[Dict[str, mx.array], dict, dict]:
    already = any(k.endswith(".scales") for k in weights)
    stats = {"quantized": 0, "kept": 0, "skipped_group": []}
    per_layer: Dict[str, dict] = {}
    out: Dict[str, mx.array] = {}

    if already:
        log("  source is already quantized; keeping its quantization and only removing unused weights")
        for key in sorted(weights):
            value = weights[key]
            mx.eval(value)
            out[key] = value
        return out, per_layer, {**stats, "passthrough": True}

    for key in sorted(weights):
        value = weights[key]
        bits = plan_bits(key, value, args)
        if bits is not None and value.shape[-1] % args.group_size != 0:
            stats["skipped_group"].append(key)
            bits = None
        if bits is None:
            if value.dtype == mx.float32 and args.float_dtype != "float32":
                value = value.astype(getattr(mx, args.float_dtype))
            mx.eval(value)
            out[key] = value
            stats["kept"] += 1
            continue
        packed, scales, biases = mx.quantize(value, group_size=args.group_size, bits=bits)
        mx.eval(packed, scales, biases)
        base = key[: -len(".weight")]
        out[key] = packed
        out[base + ".scales"] = scales
        out[base + ".biases"] = biases
        if bits != args.bits:
            per_layer[base] = {"group_size": args.group_size, "bits": bits}
        stats["quantized"] += 1
        weights[key] = None  # release the full-precision tensor
    return out, per_layer, stats


def tensor_bytes(value: mx.array) -> int:
    return int(value.size) * int(value.dtype.size)


def size_report(weights: Dict[str, mx.array]) -> Dict[str, float]:
    groups = {"language model": 0, "vision tower": 0, "projector": 0}
    for key, value in weights.items():
        if key.startswith("language_model."):
            groups["language model"] += tensor_bytes(value)
        elif key.startswith("vision_tower."):
            groups["vision tower"] += tensor_bytes(value)
        else:
            groups["projector"] += tensor_bytes(value)
    return {name: size / 1e9 for name, size in groups.items()}


# --------------------------------------------------------------------------------------
# Prompt: pre-tokenized with the reference tokenizer
# --------------------------------------------------------------------------------------


def time_label(frames_back: int) -> str:
    seconds = -0.5 * frames_back
    return "<t=0.0s>" if frames_back == 0 else f"<t={seconds:.1f}s>"


def render_template(tokenizer, labels: List[str], question: str, system_prompt: str) -> str:
    content: List[dict] = [{"type": "text", "text": CAMERA_PREFIX}]
    for label in labels:
        content.append({"type": "text", "text": label})
        content.append({"type": "image"})
    content.extend([{"type": "text", "text": "\n"}, {"type": "text", "text": question}])
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    # Scene Q&A omits the empty think block that the driving prompt ends with.
    if text.endswith(CLOSED_THINKING):
        text = text[: -len(CLOSED_THINKING)]
    return text


def special_token_strings(tokenizer) -> List[str]:
    tokens = set(tokenizer.all_special_tokens) | set(tokenizer.get_added_vocab().keys())
    return sorted((t for t in tokens if t), key=len, reverse=True)


def encode(tokenizer, text: str) -> List[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"]) if text else []


def reference_ids(tokenizer, text: str, image_token: str, counts: List[int]) -> List[int]:
    """Tokenize the way the reference processor does: expand placeholders, then tokenize."""
    for count in counts:
        text = text.replace(image_token, "<|qa_placeholder|>" * count, 1)
    text = text.replace("<|qa_placeholder|>", image_token)
    return list(tokenizer(text)["input_ids"])


def build_prompt_assets(tokenizer, config: dict, system_prompt: str) -> dict:
    image_token = tokenizer.convert_ids_to_tokens(config["image_token_id"])
    if not isinstance(image_token, str) or not image_token:
        raise ConversionError("The tokenizer has no token for image_token_id")

    label_a, label_b, question_mark = "LABELSENTINELAAA", "LABELSENTINELBBB", "QUESTIONSENTINELQQQ"
    text = render_template(tokenizer, [label_a, label_b], question_mark, system_prompt)
    try:
        ia, ib, iq = text.index(label_a), text.index(label_b), text.index(question_mark)
    except ValueError as error:
        raise ConversionError("The chat template dropped part of the prompt") from error
    if not ia < ib < iq:
        raise ConversionError("The chat template reordered the prompt")
    head = text[:ia]
    block = text[ia + len(label_a) : ib]
    rest = text[ib + len(label_b) : iq]
    tail = text[iq + len(question_mark) :]
    if not rest.startswith(block) or block.count(image_token) != 1:
        raise ConversionError(
            "Could not find one image placeholder per image in the rendered chat template"
        )
    after = rest[len(block) :]
    block_pre, block_post = block.split(image_token)

    specials = special_token_strings(tokenizer)

    def last_special_end(value: str) -> int:
        end = 0
        for token in specials:
            index = value.rfind(token)
            if index >= 0:
                end = max(end, index + len(token))
        return end

    def first_special_start(value: str) -> int:
        start = len(value)
        for token in specials:
            index = value.find(token)
            if index >= 0:
                start = min(start, index)
        return start

    # Everything up to the last special token before the question is tokenized now. The
    # text between that token and the next special token is tokenized on the phone,
    # together with the question, so token merges at the edges stay exact.
    before_question = block_post + after
    cut = last_special_end(before_question)
    question_prefix_ids = encode(tokenizer, before_question[:cut])
    question_prefix_text = before_question[cut:]
    cut = first_special_start(tail)
    question_suffix_text = tail[:cut]
    tail_ids = encode(tokenizer, tail[cut:])

    # Tokens the tokenizer adds on its own (for example a BOS token).
    probe_plain = encode(tokenizer, head)
    probe_full = list(tokenizer(head)["input_ids"])
    added_front: List[int] = []
    added_back: List[int] = []
    if probe_full != probe_plain:
        for offset in range(len(probe_full) - len(probe_plain) + 1):
            if probe_full[offset : offset + len(probe_plain)] == probe_plain:
                added_front = probe_full[:offset]
                added_back = probe_full[offset + len(probe_plain) :]
                break
        else:
            raise ConversionError("Could not work out which special tokens the tokenizer adds")

    first_ids = [
        added_front + encode(tokenizer, head + time_label(n - 1) + block_pre)
        for n in range(1, MAX_IMAGES + 1)
    ]
    between_ids = [
        encode(tokenizer, block_post + time_label(k) + block_pre) for k in range(MAX_IMAGES - 1)
    ]

    assets = {
        "max_images": MAX_IMAGES,
        "image_token": image_token,
        "image_token_id": int(config["image_token_id"]),
        "first_ids": first_ids,
        "between_ids": between_ids,
        "question_prefix_ids": question_prefix_ids,
        "question_prefix_text": question_prefix_text,
        "question_suffix_text": question_suffix_text,
        "tail_ids": tail_ids + added_back,
        "system_prompt": system_prompt,
    }

    # Check the assembled ids against the reference path for a few prompts.
    samples = [
        (1, [192], SELFTEST_QUESTION),
        (1, [160], "Is it safe to change lanes to the left? Explain."),
        (2, [192, 192], "what changed between the two frames"),
        (3, [96, 192, 176], "Describe the scene."),
    ]
    for n, counts, question in samples:
        labels = [time_label(n - 1 - i) for i in range(n)]
        reference = reference_ids(
            tokenizer, render_template(tokenizer, labels, question, system_prompt), image_token, counts
        )
        assembled = assemble_prompt_ids(assets, lambda t: encode(tokenizer, t), question, counts)
        if assembled != reference:
            raise ConversionError(
                "Pre-tokenized prompt does not match the reference tokenization for "
                f"{n} image(s) and question {question!r}.\n"
                f"  reference: {reference[:40]} ... {reference[-24:]}\n"
                f"  assembled: {assembled[:40]} ... {assembled[-24:]}"
            )
    return assets


def assemble_prompt_ids(assets: dict, encode_text, question: str, counts: List[int]) -> List[int]:
    """The same assembly the iOS processor performs."""
    n = len(counts)
    if not 1 <= n <= assets["max_images"]:
        raise ConversionError(f"between 1 and {assets['max_images']} images are supported")
    image_id = assets["image_token_id"]
    ids = list(assets["first_ids"][n - 1]) + [image_id] * counts[0]
    for i in range(1, n):
        ids += list(assets["between_ids"][n - 1 - i]) + [image_id] * counts[i]
    ids += list(assets["question_prefix_ids"])
    ids += encode_text(assets["question_prefix_text"] + question.strip() + assets["question_suffix_text"])
    ids += list(assets["tail_ids"])
    return ids



# --------------------------------------------------------------------------------------
# Self-test and verification
# --------------------------------------------------------------------------------------


def selftest_pixels(grid: Tuple[int, int, int], patch_dim: int, frame: int = 0) -> np.ndarray:
    """A deterministic patch tensor that Swift reproduces bit for bit."""
    _, h, w = grid
    p = np.arange(h * w, dtype=np.int64)[:, None]
    k = np.arange(patch_dim, dtype=np.int64)[None, :]
    shift = frame * SELFTEST_FRAME_STEP
    return (((p * 31 + k * 17 + shift) % 255).astype(np.float64) / 127.5 - 1.0).astype(np.float32)


def multiframe_selftest_ids(prompt_assets: dict, tokenizer, grid, merge: int) -> List[int]:
    count = grid[1] * grid[2] // merge
    return assemble_prompt_ids(
        prompt_assets, lambda t: encode(tokenizer, t), SELFTEST_MULTIFRAME_QUESTION, [count] * SELFTEST_FRAMES
    )


SELFTEST_MIN_MARGIN = 0.5  # logits closer than this can swap between MLX Python and Swift


def generate_confident(model, tokens, patches, grids, max_tokens: int) -> List[int]:
    """Greedy tokens, stopping before the first step whose top two logits nearly tie.

    A near tie can resolve either way under different kernels or rounding, so tokens after
    it are not a fair test of the port.
    """
    stop = set(model._config.get("eos_token_id", []))
    cache = model.new_cache()
    logits, delta = model.prefill(tokens, patches, grids, cache)
    out: List[int] = []
    for _ in range(max_tokens):
        row = np.array(logits[0, -1].astype(mx.float32))
        first, second = np.sort(row)[-2:][::-1]
        token = int(row.argmax())
        if first - second < SELFTEST_MIN_MARGIN or token in stop:
            break
        out.append(token)
        logits = model.step(token, delta, cache)
    return out


def run_selftests(model, selftest: dict, patch_dim: int, tokenizer) -> dict:
    """Reference tokens for the single-frame and the multi-frame self-test."""
    grid = tuple(selftest["grid"])
    pixels = selftest_pixels(grid, patch_dim)
    tokens = model.generate(selftest["input_ids"], pixels, [grid], SELFTEST_TOKENS)
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    log(f"  self-test tokens: {tokens}")
    log(f"  self-test text:   {text!r}")
    result = {"expected_tokens": tokens, "expected_text": text}

    multi = selftest.get("multiframe")
    if multi:
        frames = multi["frames"]
        stacked = np.concatenate([selftest_pixels(grid, patch_dim, f) for f in range(frames)], axis=0)
        multi_tokens = generate_confident(model, multi["input_ids"], stacked, [grid] * frames, SELFTEST_TOKENS)
        multi_text = tokenizer.decode(multi_tokens, skip_special_tokens=True)
        log(f"  {frames}-frame self-test tokens: {multi_tokens}")
        log(f"  {frames}-frame self-test text:   {multi_text!r}")
        result["multiframe"] = {**multi, "expected_tokens": multi_tokens, "expected_text": multi_text}
    return result


def verify(out_dir: Path, config: dict, prompt_assets: dict, selftest: dict, settings: dict, tokenizer, args) -> dict:
    """Run the written checkpoint with the reference implementation next to this script."""
    import cosmos3_edge_reference as reference

    log("\nChecking the written checkpoint ...")
    model = reference.load(out_dir)
    vision = config["vision_config"]
    patch_dim = vision["num_channels"] * vision["patch_size"] ** 2
    result = run_selftests(model, selftest, patch_dim, tokenizer)

    if args.image:
        from PIL import Image

        patches, image_grid = reference.preprocess_image(Image.open(args.image), settings)
        merge = vision["spatial_merge_size"] ** 2
        ids = assemble_prompt_ids(
            prompt_assets,
            lambda t: encode(tokenizer, t),
            args.question,
            [image_grid[1] * image_grid[2] // merge],
        )
        started = time.time()
        answer = model.generate(ids, patches, [image_grid], args.max_tokens)
        answer_text = tokenizer.decode(answer, skip_special_tokens=True).strip()
        if answer_text.startswith(CLOSED_THINKING):
            answer_text = answer_text[len(CLOSED_THINKING) :].strip()
        seconds = time.time() - started
        log(f"\nQ: {args.question}\nA: {answer_text}\n   ({len(answer)} tokens in {seconds:.1f}s on this machine)")
    return result


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------

MODEL_CARD = """---
library_name: mlx
tags:
- mlx
- alpamayo
- alpamayo2-edge
- cosmos3-edge
base_model: nvidia/Alpamayo2-Edge
---

# Alpamayo 2 Edge, scene Q&A only, MLX {label}

A reduced conversion of [nvidia/Alpamayo2-Edge](https://huggingface.co/nvidia/Alpamayo2-Edge)
for on-device scene question answering with MLX Swift on iPhone.

- **Kept:** the Cosmos 3 Edge vision-language backbone (SigLIP2 vision tower, projector, language model).
- **Removed:** the diffusion action expert and trajectory-generation weights. This checkpoint
  cannot predict trajectories and must not be used to control a vehicle.
- **Quantization:** {quantization}

Produced with `convert_alpamayo2_edge_qa.py` from {source}.

## License

The weights are a derivative of NVIDIA Alpamayo 2 Edge and remain subject to the license of
the original model (see the upstream model card). Read it before redistributing this file.
"""


def image_settings_for(config: dict, args) -> dict:
    vision = config["vision_config"]
    return {
        "image_mean": args.image_mean,
        "image_std": args.image_std,
        "merge_size": vision["spatial_merge_size"],
        "patch_size": vision["patch_size"],
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
    }


def write_checkpoint(out_dir: Path, weights, config, src_dir: Path, tokenizer, args, stats) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.safetensors"):
        stale.unlink()
    mx.save_safetensors(str(out_dir / "model.safetensors"), weights, metadata={"format": "mlx"})
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    tokenizer.save_pretrained(str(out_dir))
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str) and not (out_dir / "chat_template.jinja").exists():
        (out_dir / "chat_template.jinja").write_text(template, encoding="utf-8")

    quantization = config.get("quantization")
    if stats.get("passthrough"):
        described = "kept from the source checkpoint."
    elif not quantization:
        described = "none; weights are stored as in the source."
    else:
        described = f"language model {args.bits}-bit (group size {args.group_size}); " + (
            f"vision tower and projector {args.vision_bits}-bit where the layer width allows."
            if args.vision_bits
            else "vision tower and projector left in floating point."
        )
    label = f"q{quantization['bits']}" if quantization else "full precision"
    (out_dir / "README.md").write_text(
        MODEL_CARD.format(label=label, quantization=described, source=f"`{args.src}`")
    )
    for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "NOTICE", "NOTICE.md"):
        if (src_dir / name).is_file():
            shutil.copy2(src_dir / name, out_dir / name)


def write_processor_configs(out_dir: Path, settings: dict, prompt_assets: dict, selftest: dict) -> None:
    shared = {
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": settings["image_mean"],
        "image_std": settings["image_std"],
        "merge_size": settings["merge_size"],
        "patch_size": settings["patch_size"],
        "temporal_patch_size": 1,
        "resample": 3,
        "rescale_factor": 1.0 / 255.0,
        "size": {"shortest_edge": settings["min_pixels"], "longest_edge": settings["max_pixels"]},
    }
    # Read by the iOS app (MLX Swift prefers this file).
    swift_config = {
        "processor_class": "Cosmos3EdgeProcessor",
        "format_version": FORMAT_VERSION,
        **shared,
        "min_pixels": settings["min_pixels"],
        "max_pixels": settings["max_pixels"],
        "qa_prompt": prompt_assets,
        "selftest": selftest,
    }
    (out_dir / "preprocessor_config.json").write_text(json.dumps(swift_config))
    # The layout Python tooling expects.
    python_config = {
        "processor_class": "Cosmos3EdgeProcessor",
        "image_processor": {"image_processor_type": "Cosmos3EdgeImageProcessor", **shared},
    }
    (out_dir / "processor_config.json").write_text(json.dumps(python_config, indent=2))


def load_source_image_settings(src_dir: Path, args) -> None:
    merged: dict = {}
    for name in ("preprocessor_config.json", "processor_config.json"):
        path = src_dir / name
        if path.is_file():
            data = json.loads(path.read_text())
            merged.update({k: v for k, v in data.items() if not isinstance(v, dict)})
            merged.update(data.get("image_processor") or {})
    args.image_mean = list(merged.get("image_mean") or [0.5, 0.5, 0.5])
    args.image_std = list(merged.get("image_std") or [0.5, 0.5, 0.5])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="nvidia/Alpamayo2-Edge", help="Hugging Face repo id or local folder")
    parser.add_argument("--revision", default=None, help="source revision on Hugging Face")
    parser.add_argument("--out", default="Alpamayo2-Edge-QA-MLX-q4", help="output folder")
    parser.add_argument(
        "--bits", type=int, default=4, choices=[0, 3, 4, 5, 6, 8],
        help="language model bits (0 = no quantization)",
    )
    parser.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128])
    parser.add_argument(
        "--vision-bits", type=int, default=0, choices=[0, 6, 8],
        help="also quantize the vision tower and projector (0 = keep floating point)",
    )
    parser.add_argument(
        "--float-dtype", default="bfloat16", choices=["bfloat16", "float32"],
        help="dtype for float32 source tensors that are not quantized",
    )
    parser.add_argument("--min-pixels", type=int, default=163840, help="smallest image area fed to the model")
    parser.add_argument("--max-pixels", type=int, default=196608, help="largest image area fed to the model")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--lora", default=None, help="LoRA adapter (.safetensors) to merge before quantizing")
    parser.add_argument("--drop-unknown", action="store_true", help="discard tensors the backbone does not use")
    parser.add_argument("--no-verify", action="store_true", help="skip running the written checkpoint")
    parser.add_argument("--image", default=None, help="a photo to ask a question about after converting")
    parser.add_argument("--question", default=SELFTEST_QUESTION, help="question for --image")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--upload", default=None, metavar="USER/REPO", help="upload the result to Hugging Face")
    parser.add_argument("--private", action="store_true", help="create the Hugging Face repo as private")
    args = parser.parse_args(argv)
    if args.bits == 0 and args.vision_bits:
        parser.error("--vision-bits needs --bits to be set")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out).expanduser()
    src_dir = resolve_source(args.src, args.revision)
    source_config = json.loads((src_dir / "config.json").read_text())
    load_source_image_settings(src_dir, args)

    log(f"Reading weights from {src_dir}")
    weights, dropped = load_source_weights(weight_files(src_dir))
    log(f"  {len(weights)} tensors kept, {dropped} dropped (action expert and trajectory generation)")
    config = build_config(source_config, weights)
    check_keys(weights, config, args.drop_unknown)

    if args.lora:
        merge_lora(weights, Path(args.lora))

    log("Quantizing ...")
    quantized, per_layer, stats = quantize_weights(weights, args)
    if stats.get("passthrough"):
        source_quantization = source_config.get("quantization") or {}
        config["quantization"] = {
            k: v for k, v in source_quantization.items() if not k.startswith("expert.")
        }
    elif args.bits:
        config["quantization"] = {"group_size": args.group_size, "bits": args.bits, "mode": "affine", **per_layer}
        log(f"  {stats['quantized']} tensors quantized, {stats['kept']} left in floating point")
        if stats["skipped_group"]:
            log(
                f"  {len(stats['skipped_group'])} layers left in floating point because their width "
                f"is not a multiple of {args.group_size}"
            )
    else:
        log("  --bits 0: weights left in floating point")
    config["conversion"] = {
        "tool": "ondevice-driving-vlm/convert_alpamayo2_edge_qa.py",
        "format_version": FORMAT_VERSION,
        "source": args.src,
        "qa_only": True,
    }

    log("Preparing the prompt ...")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(src_dir))
    template_file = src_dir / "chat_template.jinja"
    if not getattr(tokenizer, "chat_template", None) and template_file.is_file():
        tokenizer.chat_template = template_file.read_text(encoding="utf-8")
    prompt_assets = build_prompt_assets(tokenizer, config, args.system_prompt)
    merge = config["vision_config"]["spatial_merge_size"] ** 2
    selftest = {
        "grid": list(SELFTEST_GRID),
        "question": SELFTEST_QUESTION,
        "input_ids": assemble_prompt_ids(
            prompt_assets,
            lambda t: encode(tokenizer, t),
            SELFTEST_QUESTION,
            [SELFTEST_GRID[1] * SELFTEST_GRID[2] // merge],
        ),
        "multiframe": {
            "question": SELFTEST_MULTIFRAME_QUESTION,
            "frames": SELFTEST_FRAMES,
            "frame_step": SELFTEST_FRAME_STEP,
            "input_ids": multiframe_selftest_ids(prompt_assets, tokenizer, SELFTEST_GRID, merge),
        },
    }
    settings = image_settings_for(config, args)

    log(f"Writing {out_dir}")
    write_checkpoint(out_dir, quantized, config, src_dir, tokenizer, args, stats)
    write_processor_configs(out_dir, settings, prompt_assets, selftest)

    report = size_report(quantized)
    quantized = None  # the check below reloads the file; do not hold two copies

    if not args.no_verify:
        selftest.update(verify(out_dir, config, prompt_assets, selftest, settings, tokenizer, args))
        write_processor_configs(out_dir, settings, prompt_assets, selftest)

    log("\nCheckpoint size")
    for name, size in report.items():
        log(f"  {name:<15} {size:6.2f} GB")
    log(f"  {'total':<15} {sum(report.values()):6.2f} GB")

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.upload, exist_ok=True, private=args.private)
        api.upload_folder(folder_path=str(out_dir), repo_id=args.upload)
        log(f"\nUploaded to https://huggingface.co/{args.upload}")

    log("\nDone.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ConversionError as error:
        print(f"\nConversion failed: {error}", file=sys.stderr)
        sys.exit(1)
