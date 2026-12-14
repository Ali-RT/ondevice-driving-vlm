#!/usr/bin/env python3
"""Add the multi-frame self-test to a checkpoint converted before it existed.

    python update_selftest.py Alpamayo2-Edge-QA-MLX-q4

Rebuilds the self-test entry of ``preprocessor_config.json`` (single frame and
four consecutive frames) with the reference implementation next to this script. The
weights are not touched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import convert_alpamayo2_edge_qa as converter
import cosmos3_edge_reference as reference


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    out_dir = Path(argv[0]).expanduser()
    config_path = out_dir / "preprocessor_config.json"
    processor_config = json.loads(config_path.read_text())
    config = json.loads((out_dir / "config.json").read_text())

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(out_dir))
    prompt_assets = processor_config["qa_prompt"]
    merge = config["vision_config"]["spatial_merge_size"] ** 2
    grid = tuple(processor_config["selftest"]["grid"])
    single_ids = converter.assemble_prompt_ids(
        prompt_assets,
        lambda t: converter.encode(tokenizer, t),
        converter.SELFTEST_QUESTION,
        [grid[1] * grid[2] // merge],
    )
    if single_ids != processor_config["selftest"]["input_ids"]:
        raise SystemExit("The stored single-frame prompt differs from a fresh assembly; reconvert instead.")

    selftest = {
        "grid": list(grid),
        "question": converter.SELFTEST_QUESTION,
        "input_ids": single_ids,
        "multiframe": {
            "question": converter.SELFTEST_MULTIFRAME_QUESTION,
            "frames": converter.SELFTEST_FRAMES,
            "frame_step": converter.SELFTEST_FRAME_STEP,
            "input_ids": converter.multiframe_selftest_ids(prompt_assets, tokenizer, grid, merge),
        },
    }
    model = reference.load(out_dir)
    vision = config["vision_config"]
    patch_dim = vision["num_channels"] * vision["patch_size"] ** 2
    selftest.update(converter.run_selftests(model, selftest, patch_dim, tokenizer))

    old = processor_config["selftest"].get("expected_tokens")
    if old is not None and old != selftest["expected_tokens"]:
        raise SystemExit("Single-frame reference tokens changed; the checkpoint or reference code differs.")
    processor_config["selftest"] = selftest
    config_path.write_text(json.dumps(processor_config))
    print(f"Updated {config_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
