# Notices

This repository contains code only. It does not contain model weights.

## Model

**NVIDIA Alpamayo 2 Edge** (`nvidia/Alpamayo2-Edge`). Weights are released by NVIDIA under
the OpenMDW License Agreement, version 1.1; NVIDIA's inference code is released under the
Apache License 2.0. Checkpoints produced by the converter in this repository are
derivatives of those weights and stay subject to their license.

## Code this project builds on

- **Hugging Face Transformers**, `cosmos3_edge` model (Apache License 2.0, NVIDIA Corporation
  and The HuggingFace Inc. team). The Python reference and the Swift port were written from
  this implementation's behavior and are tested against it.
- **mlx-vla** by SMJD11, a fork of mlx-vlm (MIT License, Copyright 2025 Prince Canuma). Its
  MLX port of Alpamayo 2 Edge was studied for this project, and the list of
  trajectory-generation weights that the converter drops is adapted from it.
- **MLX Swift LM** (`ml-explore/mlx-swift-lm`, MIT License, Copyright 2024 ml-explore). The
  Swift port implements its model and processor protocols and follows the structure of its
  Qwen3-VL implementation.
- **MLX** and **MLX Swift** (MIT License, ml-explore).
- **swift-transformers**, **swift-huggingface** and **swift-jinja** (Apache License 2.0,
  Hugging Face); **swift-crypto**, **swift-collections**, **swift-numerics**, **swift-asn1**
  (Apache License 2.0, Apple); **EventSource** (MIT) and **yyjson** (MIT), pulled in by
  the Swift packages above.
- Mac tools only, not shipped in the app: **PyTorch** (BSD-style) and **coremltools**
  (BSD 3-Clause, Apple) for the Core ML export; **Transformers** for the converter test.

## Model files made with this repository

The 4-bit checkpoint, `vision.mlmodelc` and the heads-up adapter are all derived from
NVIDIA's weights. Anyone who distributes them must include the OpenMDW 1.1 agreement and
NVIDIA's notices; the converter copies the source's `LICENSE` into every checkpoint it
writes. Outputs of the model (answers, logs, clips) carry no obligations under OpenMDW 1.1.

"NVIDIA", "Alpamayo" and "Cosmos" are trademarks of NVIDIA Corporation. This project is not
affiliated with or endorsed by NVIDIA.
