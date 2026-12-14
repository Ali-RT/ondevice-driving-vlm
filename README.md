# Alpamayo 2 Edge on iPhone

NVIDIA's [Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) driving model, cut
down to its vision-language part, quantized to 4 bits and running entirely on an iPhone 16
Pro Max: no server, no network. Point the phone at the road and it answers questions about
the scene, speaks short heads-ups while you drive ("A cyclist is visible ahead"), and shows
what the driving model would do, as advice only.

![Drive mode on a recorded drive: heads-up, Shadow driver reasoning and the model's scene description](docs/media/drive-demo.gif)

*A recorded drive in the rain. Shadow driver and heads-up: on the phone, live. Scene panel:
the same model and weights, run afterwards on the Mac. Street names, origin and destination
are removed.*

> **Research demo, not a driving aid.** The model does not plan or steer, and its answers
> can be wrong. The driver drives.

## Results

| | |
|---|---|
| Model on the phone | 2.1 GB: 2.0 B-weight language model in 4 bits, SigLIP2 vision tower in BF16 |
| Port correctness | Phone output matches the Python reference token for token (self-test, 1 and 4 frames) |
| Heads-up latency, desk | **1.0 s** after the newest frame (was 3.4 s), iPhone 16 Pro Max |
| Heads-up latency, on the road | about 3.4 s median, 1.5 to 1.8 s late in drives (being investigated with the drive logs) |
| Heads-up quality, original + yes/no check | precision **0.89**, recall 0.39 (2 hand-labelled drives, 18 events) |
| Heads-up quality, fine-tuned (on by default) | precision 0.75, recall **0.50**, no check needed |

The quality numbers come from few events: read them as a direction, not two decimals.

## What's inside

| Technique | Where | Effect |
|---|---|---|
| Checkpoint surgery and 4-bit quantization | `convert/convert_alpamayo2_edge_qa.py` | 5 GB BF16 to 2.1 GB, action expert removed |
| Swift port of the backbone (MLX Swift) | `Sources/Cosmos3EdgeMLX/` | Runs on the iPhone GPU, M-RoPE for video frames |
| Vision tower on the Neural Engine (Core ML, fp16) | `convert/export_vision_coreml.py` | GPU left to the language model, 0.8 GB less memory |
| Scene cache: frames read once, reused by every question | `AlpamayoScene.swift` | The yes/no check costs 0.12 s instead of 1.3 s |
| Read-ahead of the older frame | `App/AlpamayoQA/DriveAdvisor.swift` | Only the newest frame is read after it arrives |
| Self-check before speaking (P(yes) from one token) | `DriveTuning.swift` | Precision 0.28 to 0.89 |
| LoRA fine-tune, self-distilled from the check | `tools/drive-replay/finetune_headsup.py` | No phantom cyclists or commands, recall 0.39 to 0.50 |
| Replay evaluation on recorded drives | `tools/drive-replay/` | Every change scored before it reaches the phone |

```mermaid
flowchart LR
    HF["nvidia/Alpamayo2-Edge<br/>(5 GB, BF16)"] --> CONV["convert/<br/>strip + 4-bit"]
    CONV --> CKPT["Checkpoint 2.1 GB<br/>+ vision.mlmodelc<br/>+ heads-up adapter"]
    CKPT --> APP
    subgraph APP["iPhone app"]
        CAM["Camera frames<br/>every 0.5 s"] --> VIS["Vision tower<br/>Neural Engine"]
        VIS --> LM["Language model<br/>GPU, MLX"]
        MAP["Apple Maps<br/>directions"] --> LM
        LM --> OUT["Answers, spoken heads-ups,<br/>Shadow driver advice"]
        OUT --> LOG["Drive log + video"]
    end
    LOG --> REPLAY["tools/drive-replay/<br/>score, fine-tune, render"]
    REPLAY --> CKPT
```

## The app

- **Photo** and **Live camera**: ask anything about a photo or the newest camera frames.
- **Drive**: turn-by-turn directions from Apple Maps, spoken heads-ups about road users
  and road works, and a silent **Shadow driver** panel with the model's own driving
  reasoning ("Change lanes to the left to prepare for our upcoming left turn"). Every
  drive is logged with video for replay. See [docs/drive-mode.md](docs/drive-mode.md).

## Quick start

1. **Get the model** (2.9 GB): download the ready-made files from Hugging Face,
   [ali-rt/Alpamayo2-Edge-QA-MLX-q4](https://huggingface.co/ali-rt/Alpamayo2-Edge-QA-MLX-q4):
   the 4-bit model, the Neural Engine vision model and the fine-tuned heads-up adapter.
   ```bash
   pip install -U huggingface_hub
   hf download ali-rt/Alpamayo2-Edge-QA-MLX-q4 --local-dir Alpamayo2-Edge-QA-MLX-q4
   ```
   Or convert it yourself from NVIDIA's weights (Python 3.12, see [docs/setup.md](docs/setup.md)):
   ```bash
   cd convert && python3.12 -m venv .venv && source .venv/bin/activate
   pip install -r requirements-lock.txt     # the exact versions behind the results
   python convert_alpamayo2_edge_qa.py --out Alpamayo2-Edge-QA-MLX-q4
   python export_vision_coreml.py Alpamayo2-Edge-QA-MLX-q4
   ```
2. **Build** the app: `brew install xcodegen`, then `cd App && xcodegen && open AlpamayoQA.xcodeproj`,
   set your signing team and run on an iPhone with 8 GB of memory.
3. **Copy the model** to the phone: in Finder, open the iPhone, Files, and drop the
   `Alpamayo2-Edge-QA-MLX-q4` folder onto the app, renamed `Model`.
4. **Self-test**: Settings > Run self-test. "Passed" means the phone matches the Python
   reference token for token.
5. **Drive**: mount the phone facing forward, pick a destination, start.

The fine-tuned heads-ups (on by default) use `headsup-adapter.safetensors` from the model
folder; without it the app uses the original model with the yes/no check. Train your own
from recorded drives with `tools/drive-replay/finetune_headsup.py`.

Full steps and troubleshooting: [docs/setup.md](docs/setup.md).

## Repository

```
convert/               Mac converter, Python reference model, Core ML vision export
Sources/Cosmos3EdgeMLX Swift package: the model port and the AlpamayoQAEngine API
App/                   the iOS app (SwiftUI, generated with XcodeGen)
tools/drive-replay/    replay, evaluation, fine-tuning and showcase clips for recorded drives
experiments/           probes that did not ship (language model on the Neural Engine)
docs/                  setup, Drive mode, how it works, publishing the models
```

More: [how it works](docs/architecture.md), [Drive mode and its tuning](docs/drive-mode.md),
[the replay tools](tools/drive-replay/README.md),
[experiments](experiments/README.md).

## Status

- Converter, Swift port and app: working on the real weights, on an iPhone 16 Pro Max.
  The self-test passes on the phone.
- Converter CI: `convert/tests/compare_with_transformers.py` checks the converter and the
  Python reference against NVIDIA's official Transformers code on a tiny random model.
- Drive mode: experimental. Tested on five real drives in December 2026.
- Next: measure heat and throttling on long drives (now logged), crop sky and dashboard
  from the frames (40% fewer image tokens at the same score on the replays), more labelled
  drives for the fine-tune.

## Future development and collaboration

This is an open research project, and it is looking for collaborators. Good places to
start:

- **On-road speed.** Heads-ups take about 3.4 s on the road against 1.0 s on the desk; the
  drive logs now record heat, battery and memory to find out why.
- **Fewer image tokens.** Cropping sky and dashboard kept the replay score with 40% fewer
  tokens; it needs a Core ML vision model for the cropped shape and a crop that follows the
  phone mount.
- **The language model on the Neural Engine.** Promising in `experiments/`, not built.
- **Better heads-ups.** More labelled drives, other cities and weather, and a stronger
  fine-tune.
- **Other devices.** iPads, other iPhones, and Android with a different runtime.

Interested? [Open an issue](../../issues/new/choose): a bug, an idea, or a note about what
you would like to work on. Drive recordings are welcome as long as they are anonymised (see
[CONTRIBUTING.md](CONTRIBUTING.md)).

## License

Code: MIT (`LICENSE`); see `NOTICE.md`. Model files ([Hugging Face](https://huggingface.co/ali-rt/Alpamayo2-Edge-QA-MLX-q4)) are a derivative of NVIDIA's,
released under the OpenMDW License 1.1: see [docs/architecture.md](docs/architecture.md#publishing).
