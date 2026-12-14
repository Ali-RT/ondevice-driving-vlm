# Contributing

Thanks for your interest. This is a research demo of a driving model running on an iPhone;
contributions of code, measurements, drives and ideas are all welcome.

## Getting started

1. Open an issue first, for anything larger than a typo: say what you want to change and
   why. Use the **Collaboration** template if you want to take on one of the areas in the
   README's "Future development" section.
2. Follow [docs/setup.md](docs/setup.md) to convert the model and build the app.
3. Run the self-test in the app (Settings > Run self-test). It must still pass.

## Pull requests

- Keep each pull request to one change, and say how you tested it: the self-test, the
  benchmark on a phone (`-autoBenchmark`), or the replay scores (`tools/drive-replay/`).
- A change to the model code (Swift or Python reference) must keep the self-test passing,
  and the converter check in CI (`convert/tests/compare_with_transformers.py`).
- A change meant to improve heads-ups should report precision and recall on the labelled
  replays, before and after (`tools/drive-replay/eval_headsup.py`).
- Never commit model weights, drive recordings or logs: they are ignored on purpose.

## Drive recordings

Recordings help, but they show public roads, other cars and where someone lives.

- Share only clips cut with `tools/drive-replay/showcase.py`, which drops street names,
  coordinates, times and file metadata, or frames without location data.
- Leave out the start and end of a drive, and blur number plates and faces that can be read.
- Never share `log.jsonl` or `track.jsonl` from a drive: they hold GPS positions.

## Safety

The app is a research demo, not a driving aid. Do not test it in a way that takes your
attention from the road: mount the phone before moving, and let the recording run.

## License

By contributing you agree that your code is released under the MIT License (`LICENSE`).
Model files stay under NVIDIA's OpenMDW 1.1 terms (see `NOTICE.md`).
