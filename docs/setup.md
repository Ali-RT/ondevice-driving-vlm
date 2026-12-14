# Setup: convert, install, self-test

From zero to the app answering on your iPhone. Back to the [README](../README.md).

## Requirements

- An Apple Silicon Mac with a recent Xcode (the pinned MLX Swift needs Swift 6.2) and Python 3.12 (coremltools, used for the Neural Engine export, has no build for 3.14 yet).
- An iPhone with 8 GB of memory or more. This was sized for an iPhone 16 Pro Max.
- A Hugging Face account that has accepted the terms of `nvidia/Alpamayo2-Edge`, if the repository is gated.

## 1. Convert and quantize (on the Mac)

```bash
cd convert
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt   # or requirements.txt for the newest versions
hf auth login                    # only if the source repository is gated

python convert_alpamayo2_edge_qa.py \
    --src nvidia/Alpamayo2-Edge \
    --out Alpamayo2-Edge-QA-MLX-q4 \
    --image some_road_photo.jpg --question "What hazards are visible ahead?"
```

This downloads the BF16 release (about 5 GB), writes the Q&A-only 4-bit checkpoint, reloads
it, records the self-test tokens, and answers the question about your photo on the Mac. If
that answer is sensible, the checkpoint is good.

Expected size of the result:

| Part | Stored as | Size |
|---|---|---|
| Language model (28 layers, 2.0 B weights) | 4-bit, group size 64 | about 1.1 GB |
| Vision tower (SigLIP2, 0.41 B) | BF16 | about 0.8 GB |
| Projector | BF16 | about 0.15 GB |
| **Total** | | **about 2.1 GB** |

Options worth knowing:

- `--vision-bits 8` also quantizes most of the vision tower and the projector, for about
  1.75 GB in total. On the drive replays it scored the same as the BF16 vision tower
  (heads-up precision 0.89, recall 0.39) and gave 120 of 127 answers token for token.
- `python export_vision_coreml.py <checkpoint> --check frame.jpg` writes
  `<checkpoint>/vision.mlpackage`, the vision tower as a Core ML model that can run on the
  Neural Engine. It needs the BF16 vision tower (no `--vision-bits`). See "Speed".
- `--bits 6` or `--bits 8` trade size for fidelity. `--bits 0` keeps everything in BF16
  (about 4.9 GB, too large for an 8 GB phone).
- `--src` also accepts an MLX conversion of the full model, or a local folder. An already
  quantized source is passed through: the unused weights are removed and nothing is requantized.
- Weights stay in BF16. Do not cast them to float16: the language model squares its
  activations (ReLU squared), which overflows float16 easily.

To check the converter itself, without downloading anything:

```bash
pip install torch
python tests/compare_with_transformers.py
```

## 2. Get the checkpoint onto the phone

Either of these works; the app prefers a local copy when both exist.

- **Hugging Face (also what you want for publishing).** Add `--upload yourname/Alpamayo2-Edge-QA-MLX-q4`
  to the convert command, or upload the output folder yourself. Enter that repository id
  in the app's settings. The app downloads it on first launch.
- **Copy by cable.** Connect the phone, open it in Finder, go to Files, and drop the output
  folder onto the app, renamed to `Model`. The app looks for `Documents/Model/config.json`.

## 3. Build the app

```bash
brew install xcodegen
cd App
xcodegen
open AlpamayoQA.xcodeproj
```

In Xcode:

1. Select the AlpamayoQA target, open Signing & Capabilities, and choose your team. Change
   the bundle identifier from `com.example.AlpamayoQA` to one of your own.
2. Choose your iPhone as the destination and run. On the first build Xcode asks you to
   trust the macros from `mlx-swift-lm`; accept.
3. If signing rejects the Increased Memory Limit entitlement on your account, delete it from
   `App/project.yml`, run `xcodegen` again and rebuild. The 4-bit checkpoint may still fit.

Prefer not to use XcodeGen? Create a new iOS App project (SwiftUI, iOS 17), delete the
generated Swift files, add the files in `App/AlpamayoQA/`, add this repository as a local
package and link `Cosmos3EdgeMLX`, then add the camera usage description and, optionally,
the Increased Memory Limit capability.

Quick iteration without a phone: on an Apple Silicon Mac you can run the same target with
the "My Mac (Designed for iPad)" destination.

### Building from the command line

The `.xcodeproj` is generated and not checked in; run `xcodegen` in `App/` after cloning
and whenever `App/project.yml` changes. One-time setup on a new Mac:

```bash
brew install xcodegen
xcodebuild -downloadComponent MetalToolchain   # MLX compiles Metal shaders
```

Then build and install, passing your own signing team and a bundle identifier you can
register (the values in `project.yml` are placeholders):

```bash
cd App && xcodegen
xcodebuild -project AlpamayoQA.xcodeproj -scheme AlpamayoQA -configuration Release \
  -destination 'generic/platform=iOS' -derivedDataPath build \
  -skipMacroValidation -allowProvisioningUpdates \
  DEVELOPMENT_TEAM=YOURTEAMID PRODUCT_BUNDLE_IDENTIFIER=com.yourname.AlpamayoQA
xcrun devicectl device install app --device <device id> \
  build/Build/Products/Release-iphoneos/AlpamayoQA.app
```

`-skipMacroValidation` stands in for the "trust macros" prompt Xcode shows for
`mlx-swift-lm`. Model weights stay out of git (see `.gitignore`); get them onto the phone as
described in section 2.

The app icon lives in `App/AlpamayoQA/Assets.xcassets`. It is drawn by
`App/make_app_icon.py` (needs Pillow): `python App/make_app_icon.py icon.png`.

## 4. Check the port: run the self-test

In the app: load the model, open Settings, tap **Run self-test**.

- **Passed** means the prompt built on the phone is identical to the reference prompt, and
  the tokens generated on the phone are identical to the ones Python generated at
  conversion time, for one frame and for four consecutive frames.
- **Prompt differs** points at the tokenizer on the phone.
- **Few or no matching tokens** points at the Swift model code. The file to compare against
  is `convert/cosmos3_edge_reference.py`; the Swift files follow it function by function.

Then try your own photos. Answers are generated greedily, as in NVIDIA's Q&A code.

## Troubleshooting

- **Converter stops with "expected tensors are missing" or "not part of the Q&A backbone".**
  The real checkpoint names differ from what `map_key` expects. The message lists examples;
  adjust `map_key`, or pass `--drop-unknown` if the listed tensors are clearly not needed.
- **Swift does not compile after moving the MLX Swift pin.** `mlx-swift-lm` changes the
  protocol that models implement fairly often. `Package.swift` pins the commit the port was
  written against; the closest sibling to compare with is `Qwen3VL.swift` in that repository.
- **App is killed while loading.** Memory. Check Settings for the memory available to the
  app, keep the Increased Memory Limit entitlement, close other apps, or convert with
  `--vision-bits 8`.
- **"unsupportedModelType".** `Cosmos3EdgeRegistration.register()` has to run before
  loading. `AlpamayoQAEngine.load` does this for you.
