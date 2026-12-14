# Experiments

Probes that informed decisions but are not part of the app.

## ane-language-model: the language model on the Neural Engine?

`ane_lm_probe_stateless.py <layers> <tokens> [pal]` converts a few decoder layers with the
checkpoint's shapes (random weights: speed only) to Core ML and times them on the Neural
Engine and the GPU. Measured on an M-series Mac, scaled to 28 layers, 4-bit palettized,
without the KV cache and the 135k-token output head:

| | Neural Engine | GPU (Core ML) |
|---|---|---|
| Prefill, 512 tokens | about 229 ms | about 328 ms |
| One decode token | about 16 ms | about 66 ms |

Promising, but `ane_lm_probe.py`, the version with a stateful KV cache that a real port
needs, does not compile for the Neural Engine as written. A real port means restructuring
the model for the Neural Engine (chunked layers, cache passed in and out), so it was not
taken further: the GPU path is already at 1.0 s per heads-up.

Run them with the converter's environment: `source convert/.venv/bin/activate`.
