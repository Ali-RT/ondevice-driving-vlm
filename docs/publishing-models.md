# Publishing the model files

The published files: [ali-rt/Alpamayo2-Edge-QA-MLX-q4](https://huggingface.co/ali-rt/Alpamayo2-Edge-QA-MLX-q4).
The steps below are how they were made, to publish your own conversion or adapter.

The code is in git; the model files are not (they are large, and they are a derivative of
NVIDIA's weights, see [Publishing](architecture.md#publishing) for the license terms). To
let someone else run the demo, publish them to Hugging Face. The app downloads a public
repository by its id; for a private one, people download it on a Mac (`hf download`) and
copy the folder to the phone by cable.

What the phone needs, in one folder (`Documents/Model` on the phone):

| File | Made by | Size |
|---|---|---|
| `config.json`, `model.safetensors`, tokenizer and preprocessor files | `convert/convert_alpamayo2_edge_qa.py` | 2.1 GB |
| `vision.mlmodelc/` (Neural Engine vision tower, optional) | `convert/export_vision_coreml.py`, then `xcrun coremlcompiler compile` | 0.8 GB |
| `headsup-adapter.safetensors` + `headsup-adapter.json` (fine-tuned heads-ups, optional) | `tools/drive-replay/finetune_headsup.py train` | 13 MB |

## Steps (run them yourself: uploading publishes the files)

```bash
cd convert
source .venv/bin/activate

# 1. Assemble the folder the phone uses.
cp -R Alpamayo2-Edge-QA-MLX-q4 ../release-model
xcrun coremlcompiler compile Alpamayo2-Edge-QA-MLX-q4/vision.mlpackage ../release-model
cp adapters/headsup-2026-12-13.safetensors ../release-model/headsup-adapter.safetensors
cp adapters/headsup-2026-12-13.json        ../release-model/headsup-adapter.json
rm -rf ../release-model/vision.mlpackage   # the compiled .mlmodelc is what the phone loads

# 2. Check the license files travelled with it (the converter copies LICENSE and NOTICE).
ls ../release-model

# 3. Upload. Private first; make it public only when you are happy with the model card.
hf auth login
hf repo create <you>/Alpamayo2-Edge-QA-MLX-q4 --private
hf upload <you>/Alpamayo2-Edge-QA-MLX-q4 ../release-model .
```

Then, in the app: Settings > model source > `<you>/Alpamayo2-Edge-QA-MLX-q4`.

## Before making it public

- Add a model card (`README.md` in the upload) that names NVIDIA's model, the OpenMDW 1.1
  license, what was removed (the action expert), the quantization, and the limits: not a
  driving aid.
- Drive recordings, logs and showcase clips stay out of the repository and the model
  repository (`drive-replays/` is ignored). Showcase clips made with
  `tools/drive-replay/showcase.py` drop street names, coordinates, times and file
  metadata, but number plates of other cars can still be readable: blur them before a
  public post.
