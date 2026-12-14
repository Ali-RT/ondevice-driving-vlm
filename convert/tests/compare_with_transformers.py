#!/usr/bin/env python3
"""Check the converter and the MLX reference against the official Transformers model.

Builds a tiny, randomly initialised ``Cosmos3EdgeForConditionalGeneration`` (the backbone
of Alpamayo 2 Edge), saves it the way NVIDIA's checkpoints are laid out, converts it, and
compares, on the same inputs:

  * image preprocessing (resize, normalisation, patch order),
  * the 3-D position ids,
  * next-token logits for a prompt with images,
  * step-by-step decoding with a key/value cache against a full forward pass.

Needs: torch, transformers>=5.17, mlx, pillow, tokenizers. No model download.

    python tests/compare_with_transformers.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import mlx.core as mx  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402
from transformers.models.cosmos3_edge import (  # noqa: E402
    Cosmos3EdgeConfig,
    Cosmos3EdgeForConditionalGeneration,
)
from transformers.models.cosmos3_edge.image_processing_pil_cosmos3_edge import (  # noqa: E402
    Cosmos3EdgeImageProcessorPil,
)

import convert_alpamayo2_edge_qa as converter  # noqa: E402
import cosmos3_edge_reference as reference  # noqa: E402

SPECIALS = [
    "<pad>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<|video_pad|>", "<|image_pad|>",
    "<|vision_start|>", "<|vision_end|>", "<|traj_future_start|>",
]
TEMPLATE = (
    "{%- for message in messages %}<|im_start|>{{ message.role }}\n"
    "{%- for part in message.content %}{%- if part.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{%- else %}{{ part.text }}{%- endif %}{%- endfor %}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and not enable_thinking %}<think></think>{%- endif %}{%- endif %}"
)


def toy_tokenizer(with_bos: bool) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = [
        "You are a driving assistant that generates safe and accurate actions.",
        "Front camera: <t=0.0s> <t=-0.5s> <t=-1.0s> system user assistant",
        "What hazards are visible ahead? Is it safe to change lanes to the left? Explain.",
        "what changed between the two frames Describe the scene. <think></think>",
    ] * 20
    tok.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=400, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        ),
    )
    if with_bos:
        tok.post_processor = processors.TemplateProcessing(
            single="<s> $A", special_tokens=[("<s>", tok.token_to_id("<s>"))]
        )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", pad_token="<pad>",
        additional_special_tokens=SPECIALS[3:],
    )
    fast.chat_template = TEMPLATE
    return fast


def build_source(folder: Path, with_bos: bool, alpamayo_layout: bool):
    """A tiny official model, saved like an Alpamayo 2 Edge checkpoint."""
    tokenizer = toy_tokenizer(with_bos)
    vocab = len(tokenizer)
    ids = {name: tokenizer.convert_tokens_to_ids(name) for name in SPECIALS}
    config = Cosmos3EdgeConfig(
        text_config=dict(
            vocab_size=vocab, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            rope_parameters={"rope_type": "default", "rope_theta": 1e8, "mrope_section": [6, 5, 5]},
            eos_token_id=ids["<|im_end|>"],
        ),
        vision_config=dict(
            hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_patches=16
        ),
        projector_hidden_size=192,
        image_token_id=ids["<|image_pad|>"],
        video_token_id=ids["<|video_pad|>"],
        vision_start_token_id=ids["<|vision_start|>"],
        vision_end_token_id=ids["<|vision_end|>"],
    )
    torch.manual_seed(0)
    model = Cosmos3EdgeForConditionalGeneration(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                parameter.normal_(0.0, 0.08)
            elif parameter.ndim == 1:
                parameter.add_(torch.randn_like(parameter) * 0.05)

    state = {k: mx.array(v.detach().float().numpy()) for k, v in model.state_dict().items()}
    source_config = config.to_dict()
    if alpamayo_layout:
        state = {f"vlm.{k}": v for k, v in state.items()}
        state["expert.llm.layers.0.mlp.fc1.weight"] = mx.zeros((4, 4))
        state["expert.action_out_proj.weight"] = mx.zeros((4, 4))
        state["vlm.model.language_model.time_embedder.linear_1.weight"] = mx.zeros((4, 4))
        state["vlm.model.language_model.layers.0.mlp_moe_gen.fc1.weight"] = mx.zeros((4, 4))
        source_config = {
            "model_type": "alpamayo2_edge",
            "vlm_config": source_config,
            "traj_ids": {"history_id0": 300, "future_id0": 340, "future_start": ids["<|traj_future_start|>"]},
            "history_vocab_size": 40,
            "future_vocab_size": 40,
        }
    else:
        source_config["traj_ids"] = {
            "history_id0": 300, "future_id0": 340, "future_start": ids["<|traj_future_start|>"],
        }
        source_config["history_vocab_size"] = 40
        source_config["future_vocab_size"] = 40
    folder.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(folder / "model.safetensors"), state, metadata={"format": "pt"})
    (folder / "config.json").write_text(json.dumps(source_config))
    tokenizer.save_pretrained(str(folder))
    return model, tokenizer, config


def random_image(width: int, height: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    low = rng.integers(0, 255, size=(height // 8 + 1, width // 8 + 1, 3), dtype=np.uint8)
    return Image.fromarray(low).resize((width, height), Image.Resampling.BILINEAR)


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'ok' if ok else 'FAIL'}] {name}{' - ' + detail if detail else ''}")
    return ok


def run_case(with_bos: bool, alpamayo_layout: bool) -> bool:
    passed = True
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "src", Path(tmp) / "out"
        official, tokenizer, hf_config = build_source(src, with_bos, alpamayo_layout)
        min_pixels, max_pixels = 32 * 32 * 12, 32 * 32 * 20

        # Full precision conversion: must agree with the official model closely.
        converter.main([
            "--src", str(src), "--out", str(out), "--bits", "0", "--float-dtype", "float32",
            "--min-pixels", str(min_pixels), "--max-pixels", str(max_pixels),
        ])
        config = json.loads((out / "config.json").read_text())
        processor_config = json.loads((out / "preprocessor_config.json").read_text())
        model = reference.load(out)
        settings = {k: processor_config[k] for k in (
            "image_mean", "image_std", "merge_size", "patch_size", "min_pixels", "max_pixels")}

        # 1. Image preprocessing.
        images = [random_image(321, 187, 1), random_image(160, 240, 2)]
        official_processor = Cosmos3EdgeImageProcessorPil(
            size={"shortest_edge": min_pixels, "longest_edge": max_pixels}
        )
        official_pixels = official_processor(images=images, return_tensors="np")
        patches, grids = [], []
        for image in images:
            p, g = reference.preprocess_image(image, settings)
            patches.append(p)
            grids.append(g)
        patches_np = np.concatenate(patches, axis=0)
        same_grid = [list(g) for g in grids] == official_pixels["image_grid_thw"].tolist()
        passed &= check("image grids", same_grid, f"{grids}")
        if same_grid:
            diff = float(np.abs(patches_np - official_pixels["pixel_values"]).max())
            passed &= check("image patches", diff < 1e-5, f"max abs diff {diff:.2e}")

        # 2. Prompt, positions and logits.
        merge = config["vision_config"]["spatial_merge_size"] ** 2
        counts = [g[1] * g[2] // merge for g in grids]
        ids = converter.assemble_prompt_ids(
            processor_config["qa_prompt"], lambda t: converter.encode(tokenizer, t),
            "Is it safe to change lanes to the left? Explain.", counts,
        )
        image_id = config["image_token_id"]
        input_ids = torch.tensor([ids])
        token_types = (input_ids == image_id).int()
        grid_tensor = torch.tensor([list(g) for g in grids])
        official_positions, official_delta = official.model.get_rope_index(
            input_ids, token_types, image_grid_thw=grid_tensor
        )
        positions, next_position = reference.mrope_positions(
            ids, grids, image_id, config["vision_config"]["spatial_merge_size"]
        )
        passed &= check(
            "position ids",
            np.array_equal(positions, official_positions[:, 0].numpy())
            and int(official_delta[0, 0]) == next_position - len(ids),
        )

        with torch.no_grad():
            official_logits = official(
                input_ids=input_ids,
                pixel_values=torch.tensor(patches_np),
                image_grid_thw=grid_tensor,
                mm_token_type_ids=token_types,
            ).logits[0].numpy()
        suppress = np.zeros((config["vocab_size"],), dtype=np.float32)
        for start, end in config["suppress_token_ranges"]:
            suppress[start:end] = -1e9
        cache = model.new_cache()
        logits, delta = model.prefill(ids, patches_np, grids, cache)
        ours = np.array(logits[0, -1])
        theirs = official_logits[-1] + suppress
        keep = suppress == 0
        diff = float(np.abs(ours[keep] - theirs[keep]).max())
        passed &= check("next-token logits", diff < 2e-3, f"max abs diff {diff:.2e}")
        passed &= check("same top token", int(ours.argmax()) == int(theirs.argmax()))
        passed &= check("trajectory tokens suppressed", bool((ours[~keep] < -1e8).all()))

        # 3. Decode with the cache, compared with a full official forward at every step.
        sequence = list(ids)
        worst = 0.0
        same_tokens = True
        for _ in range(6):
            token = int(np.array(logits[0, -1]).argmax())
            sequence.append(token)
            logits = model.step(token, delta, cache)
            full_ids = torch.tensor([sequence])
            with torch.no_grad():
                expected = official(
                    input_ids=full_ids,
                    pixel_values=torch.tensor(patches_np),
                    image_grid_thw=grid_tensor,
                    mm_token_type_ids=(full_ids == image_id).int(),
                ).logits[0, -1].numpy() + suppress
            got = np.array(logits[0, -1])
            worst = max(worst, float(np.abs(got[keep] - expected[keep]).max()))
            same_tokens &= int(got.argmax()) == int(expected.argmax())
        passed &= check("cached decoding", worst < 2e-3 and same_tokens, f"max abs diff {worst:.2e}")

        # 4. A second turn on a warm cache (text only) keeps positions consistent.
        follow = converter.encode(tokenizer, " what changed between the two frames")
        cache2 = model.new_cache()
        _, first_delta = model.prefill(ids, patches_np, grids, cache2)
        warm_logits, _ = model.prefill(follow, None, [], cache2, delta=first_delta)
        full_ids = torch.tensor([list(ids) + follow])
        with torch.no_grad():
            expected = official(
                input_ids=full_ids,
                pixel_values=torch.tensor(patches_np),
                image_grid_thw=grid_tensor,
                mm_token_type_ids=(full_ids == image_id).int(),
            ).logits[0, -1].numpy() + suppress
        diff = float(np.abs(np.array(warm_logits[0, -1])[keep] - expected[keep]).max())
        passed &= check("warm-cache continuation", diff < 2e-3, f"max abs diff {diff:.2e}")

        # 5. The quantized conversion loads, runs, and records self-test tokens.
        out_q = Path(tmp) / "out_q4"
        converter.main([
            "--src", str(src), "--out", str(out_q), "--bits", "4",
            "--min-pixels", str(min_pixels), "--max-pixels", str(max_pixels),
        ])
        quantized_config = json.loads((out_q / "preprocessor_config.json").read_text())
        expected_tokens = quantized_config["selftest"].get("expected_tokens")
        passed &= check("quantized self-test recorded", isinstance(expected_tokens, list))
        stored = mx.load(str(out_q / "model.safetensors"))
        passed &= check(
            "quantized layout",
            "language_model.model.layers.0.mlp.fc1.scales" in stored
            and "vision_tower.encoder.layers.0.mlp.fc1.scales" not in stored
            and not any(k.startswith("expert.") for k in stored),
        )
    return passed


def main() -> int:
    ok = True
    for with_bos in (False, True):
        for alpamayo_layout in (True, False):
            print(f"\ncase: tokenizer adds BOS={with_bos}, Alpamayo layout={alpamayo_layout}")
            ok &= run_case(with_bos, alpamayo_layout)
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
