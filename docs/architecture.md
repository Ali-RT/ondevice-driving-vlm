# How it works

Back to the [README](../README.md).

## How it works

- **Checkpoint.** `config.json` describes the backbone (`model_type: cosmos3_edge`).
  `model.safetensors` holds weights under the same names the Swift modules use, so nothing
  is renamed at load time. `preprocessor_config.json` holds image settings, the
  pre-tokenized prompt and the self-test.
- **Prompt.** The converter renders NVIDIA's chat template once with the reference
  tokenizer and stores the token ids around the image placeholders. On the phone only the
  question text is tokenized, which avoids depending on a second chat-template
  implementation.
- **Image.** Resized to about 0.2 megapixels (multiples of 32 pixels), normalized, cut into
  16-pixel patches. Core Graphics does the resize on the phone, so pixel values differ
  slightly from Python's bicubic resize; the self-test bypasses the resize for that reason.
- **Model.** 27-layer SigLIP2 vision tower, a projector that merges 2x2 patches into one
  token (192 tokens for a typical photo), and a 28-layer language model with rotary
  positions that track time, height and width.
- **Trajectory tokens.** The vocabulary includes 4,000 discrete trajectory tokens. They are
  masked out during generation, as in NVIDIA's Q&A code.

## Layout

```
convert/convert_alpamayo2_edge_qa.py     converter (--lora merges an adapter before quantizing)
convert/cosmos3_edge_reference.py        small MLX reference implementation (Python)
convert/export_vision_coreml.py          vision tower to Core ML (Neural Engine)
convert/tests/compare_with_transformers.py   checks both against official Transformers
Package.swift                            Swift package, pinned to one mlx-swift-lm commit
Sources/Cosmos3EdgeMLX/                  Swift port and the AlpamayoQAEngine API
  AlpamayoScene.swift                    frames read once, questions asked on the cached scene
  Cosmos3EdgeCoreMLVision.swift          Core ML vision tower; adapter loading
App/project.yml, App/AlpamayoQA/         the iOS app
tools/drive-replay/                      replay, evaluation, fine-tuning, showcase clips
experiments/                             probes that did not ship
.github/workflows/converter-check.yml    CI: runs compare_with_transformers.py
```

Using the engine from your own app:

```swift
import Cosmos3EdgeMLX

let engine = try await AlpamayoQAEngine.load(.huggingFace("yourname/Alpamayo2-Edge-QA-MLX-q4"))
for try await event in engine.ask("What hazards are visible ahead?", images: [cgImage]) {
    if case .text(let piece) = event { print(piece, terminator: "") }
}
```

## Publishing

Code: this repository is yours to publish; pick the license you want (an MIT `LICENSE` is
included as a starting point). `NOTICE.md` lists what the code builds on.

Weights: the quantized checkpoint is a derivative of NVIDIA's weights, which are released
under the OpenMDW License Agreement 1.1. That license is permissive and allows
redistribution of modified versions, on the condition that the license text and applicable
notices travel with them. The converter copies `LICENSE` and `NOTICE` files from the source
into the output folder when the source has them; if it does not, add the license text
yourself before uploading. This is a summary, not legal advice: read the
[license](https://openmdw.ai/license/1-1/) and the upstream model card.

Do not commit the weights to GitHub. Host them on Hugging Face and link to them.
