# llmlab

To fine-tune a small model from a page on your Mac:

```sh
make install
make start
```

The page opens by itself. [What the studio does](studio/README.md), and `make help` for the rest.

## The lab

A personal, open-source research lab for learning to build language models end to end: pretraining data,
tokenizers, architectures, optimizers, scaling laws, post-training and kernels. Everything is written from
scratch in PyTorch and runs on one Apple-silicon machine. The lab is built for evidence rather than for
speed: every experiment states its hypothesis and the number it expects before it runs, results are written
once and never edited, every comparison is a multi-seed sweep read against a measured noise floor, and every
from-scratch component has a parity test against a reference implementation or a closed form. Failed
hypotheses are recorded as failed.

The repository is also organised so that many coding agents can work in it in parallel: one unit of work is
one directory, nothing aggregated is committed, and each rule in `AGENTS.md` names the check or test that
enforces it. Start with `make check` (it needs `gitleaks`: `brew install gitleaks`) and `uv run llmlab index`; `research/PROGRAM.md`
and `research/ROADMAP.md` say what has been run and what comes next, and each directory under `experiments/`
holds one hypothesis, its result and what it does not show. Results here come from small models on a small
corpus: they demonstrate mechanisms, not frontier performance. Released under the MIT licence; issues and
pull requests are welcome.
