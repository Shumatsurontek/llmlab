"""llmlab: shared core of the research lab.

Map: `config` (strict run configs), `runtime` (device, cache, fingerprint), `gpu_queue` (machine-wide run
slot), `data` (datasets), `tokenizers`, `models`, `train`, `eval`, `run` (experiment entry point), `cli`.

Non-negotiables: no config field has a default; every loop and wait has a named bound; a violated bound
raises; results are written once and never overwritten.
"""
