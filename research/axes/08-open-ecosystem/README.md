# Axis 08 — Open ecosystem: frameworks, open weights and what can be rebuilt

State of the repositories, model cards and licence texts as read on 2026-12-20. Licences change between
checkpoints of the same family; re-read the licence of the exact checkpoint before using it.

Sourcing convention for this axis. Papers and registered repositories are cited by key; the `vllm` and `mlx`
keys are registered by axis 07 and cited from there. The bound of 12 repositories is smaller than the 18
frameworks in the brief plus the model families, so frameworks outside the bound and all model cards are
cited by a direct link to the primary source instead of a key. Statements
marked "verified locally" were run on this machine (Apple M5 Max, 64 GB, PyTorch 2.11.0, MPS) on 2026-12-20.

## Foundations

**A release is a subset of the arguments of the training function.** Write training as

$$\theta = T(A, D, C, E, s)$$

with architecture $A$, training data $D$, training code and hyperparameters $C$, execution environment $E$
(framework version, kernels, hardware) and seed $s$. The five notions the brief asks to separate are five
different subsets, each under its own licence:

| Notion | What is published | What it permits |
|---|---|---|
| Open weights | $\theta$, usually with $A$ and inference code, under any licence | Evaluating $f_\theta$ and its gradient: inference, fine-tuning, interpretability |
| Open training code | $C$ (and $A$) | Re-running $T$ on data and compute you supply |
| Open datasets | $D$ | Studying and changing what the model was trained on |
| Open source AI | $\theta$, the complete code to train and run it, and *data information* $I(D)$, all under terms granting use, study, modification and sharing for any purpose | Building a "substantially equivalent" system; $D$ itself is not required [@osi2024open] |
| Reproducible research | Enough of $(A, D, C, E, s)$ to evaluate $T$ again | Checking the claim, not only reusing the artefact |

The Open Source AI Definition requires three elements in the "preferred form to make modifications": data
information, the complete source code used to train and run the system, and the parameters [@osi2024open].
Open weights alone give $\theta$ and therefore $\nabla_\theta$, but not $T$: nothing about the release lets
a third party test how $\theta$ depends on $D$ or $C$.

**Reproducibility has two strengths.** For a rerun $\theta' = T(A, D, C, E', s')$:

$$\text{bitwise: } \theta' = \theta \quad (E' = E,\ s' = s) \qquad\qquad \text{statistical: } \left| \mathbb{E}_{s'}\, L(\theta') - L(\theta) \right| \le \varepsilon$$

Bitwise equality needs a deterministic $E$; statistical agreement needs several seeds and a stated
$\varepsilon$. Experiment `core-seed-determinism` measures which of the two tier 0 can offer.

**Openness is a vector, not a bit.** With $K$ audited components and $o_k \in \{0, \tfrac12, 1\}$ (closed,
partial, open), a release is $o \in \{0, \tfrac12, 1\}^K$. The two published rubrics use $K = 14$ dimensions
[@liesenfeld2024rethinking] and $K = 17$ components grouped in three classes [@white2024model]. Collapsing
$o$ to one label is where "open-washing" happens [@liesenfeld2024rethinking].

**Memory decides what tier 0 can hold.** For $N$ parameters stored on $b$ bits:

$$M_\text{weights} = \frac{N b}{8} \qquad M_\text{train}^\text{AdamW} \approx \frac{N\,(b_\theta + b_g + 2 b_m)}{8} + M_\text{act} \qquad M_\text{kv} = 2\, L\, T\, d_\text{kv}\, \frac{b}{8}$$

Full fine-tuning in float32 keeps weights, gradients and two Adam moments, so $16N$ bytes before
activations. A rank-$r$ adapter on a $d_\text{out} \times d_\text{in}$ matrix trains $r\,(d_\text{in} +
d_\text{out})$ parameters instead of $d_\text{in} d_\text{out}$. $M_\text{kv}$ is the per-sequence cache of
keys and values over $L$ layers and $T$ tokens for the attention of [@vaswani2017attention]; managing it is
the subject of [@kwon2023efficient]. The tier-0 feasibility condition is $M \le 64$ GB of unified memory
shared with the operating system. These are arithmetic identities, not measurements.

## Founding papers

- **PyTorch** [@paszke2019pytorch]. Every part of the library is "a regular Python program under the full
  control of its user". This is the technical reason a solo researcher can replace the model, the optimizer
  or the training loop without forking a framework.
- **The Open Source AI Definition 1.0** [@osi2024open]. Four freedoms (use, study, modify, share) and the
  three required elements above. It asks for information about the training data and where to obtain it,
  not for the dataset itself.
- **OLMo** [@groeneveld2024olmo]. Released "alongside open training data and training and evaluation code",
  in explicit contrast to releases of "only … model weights and inference code". It is the worked example of
  the last row of the table above.

The Transformer [@vaswani2017attention] is the architecture all the frameworks below implement; it is owned
by axis 03.

## Recent advances

**Rubrics for openness.** The Model Openness Framework rates a model on completeness and openness with
three ranked classes and names, per class, which code, data and documentation components must be released
and under which open licences [@white2024model]. Liesenfeld and Dingemanse survey over 45 text and
text-to-image systems on 14 dimensions and find that "many models are 'open weight' at best", that the
best-known models are open weights only, and that data and methods for training and fine-tuning "are rarely
shared or disclosed" [@liesenfeld2024rethinking].

**Open-weight families and their licences.** Licence = the `license` field of the Hub model card, plus the
licence text where one was opened. "Tensor count" is the `safetensors.total` field of the Hub API; it may
include non-trainable buffers (GPT-2 is listed at 137.0M although its README-stated size is 124M
[@nanogpt]). The last column is $2N$ bytes, weights only.

| Family, checkpoint read | Licence as read | Class | Tensor count | bf16 weights |
|---|---|---|---|---|
| [GPT-2](https://huggingface.co/openai-community/gpt2) | `mit` (card) | permissive | 137,022,720 | 0.27 GB |
| [Pythia 70M](https://huggingface.co/EleutherAI/pythia-70m) | `apache-2.0` (card); dataset tagged | permissive | 95,592,496 | 0.19 GB |
| [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | `apache-2.0` (card) | permissive | 134,515,008 | 0.27 GB |
| [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), [8B](https://huggingface.co/Qwen/Qwen3-8B) | `apache-2.0` (card, LICENSE file linked) | permissive | 751,632,384; 8,190,735,360 | 1.5 GB; 16.4 GB |
| [OLMo 2 7B](https://huggingface.co/allenai/OLMo-2-1124-7B) | `apache-2.0` (card); training datasets tagged | permissive | 7,298,617,344 | 14.6 GB |
| [Mistral 7B v0.3](https://huggingface.co/mistralai/Mistral-7B-v0.3), [Small 3.2 24B](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506) | `apache-2.0` (card) | permissive | 7,248,023,552; 24,011,361,280 | 14.5 GB; 48.0 GB |
| [Phi-4](https://huggingface.co/microsoft/phi-4) | `mit` (card, LICENSE file linked) | permissive | 14,659,507,200 | 29.3 GB |
| [gpt-oss 20B](https://huggingface.co/openai/gpt-oss-20b) | `apache-2.0` (card) | permissive | 20,914,757,184 | 41.8 GB |
| [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it) | `apache-2.0` (card; linked licence page is the Apache 2.0 text) | permissive | 31,273,088,876 | 62.5 GB |
| [DeepSeek-R1](https://huggingface.co/deepseek-ai/DeepSeek-R1) | `mit` for code and weights (README, section 7) | permissive | 684,489,845,504 | 1,369 GB |
| [Gemma 3 27B](https://huggingface.co/google/gemma-3-27b-it) | [Gemma Terms of Use](https://gemma.ai/resources/terms/), gated | custom | 27,432,406,640 | 54.9 GB |
| [Llama 3.3 70B](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) | [Llama 3.3 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/LICENSE), gated | custom | 70,553,706,496 | 141.1 GB |
| [Llama 4 Scout](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) | [Llama 4 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama4/LICENSE), gated | custom | 108,641,793,536 | 217.3 GB |
| [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) | code MIT; weights under the [DeepSeek License Agreement 1.0](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/LICENSE-MODEL) | custom | 684,489,845,504 | 1,369 GB |
| [Codestral 22B](https://huggingface.co/mistralai/Codestral-22B-v0.1) | [Mistral AI Non-Production License](https://mistral.ai/licences/MNPL-0.1.md) | restricted | 22,247,282,688 | 44.5 GB |

What the custom and restricted texts say about modification and redistribution, as read:

- **Llama 3.3 and Llama 4 Community Licenses.** Grant the right to "use, reproduce, distribute, copy, create
  derivative works of, and make modifications". Redistribution must carry the agreement and a "Built with
  Llama" notice; a distributed model trained with Llama materials *or their outputs* must have a name
  beginning with "Llama"; use is bound by an acceptable-use policy; a licensee above 700 million monthly
  active users must request a separate licence. Modifications belong to the licensee.
- **Gemma Terms of Use** (last modified 2026-04-01; cover Gemma 1 to 3 and derivatives, not Gemma 4).
  Permit use, modification and distribution; redistribution must pass on the use restrictions and a copy of
  the agreement, and modified files must be marked. "Model Derivatives" include models trained by
  distillation or on synthetic outputs. Google "reserves the right to restrict (remotely or otherwise)
  usage".
- **DeepSeek License Agreement 1.0** (DeepSeek-V3 weights). Use-based restrictions; derivatives, defined to
  include distillation and training on synthetic outputs, must carry at least the same restrictions. Only
  the preamble and definitions were read. DeepSeek-R1, by contrast, states that MIT covers the weights and
  allows "distillation for training other LLMs".
- **Mistral AI Non-Production License.** Use, modification and distribution for testing, research, personal
  or evaluation purposes in non-production environments only; no supply in the course of a commercial
  activity, hosted or not. Derivatives may be distributed and remain subject to the same restrictions.

Licence drift inside a family, read from Hub tags without opening the custom texts: the later DeepSeek
checkpoints ([V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2),
[V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)) are tagged `mit`; Mistral's
[Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) and
[Medium 3.5](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B), Qwen's
[Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) and Ai2's
[Olmo research preview](https://huggingface.co/allenai/Olmo-Research-Preview-72B-A4B-Base) are tagged
`other`. Their terms are **unknown** here.

**Frameworks.** nanoGPT's author marked it "very old and deprecated" in November 2025 and points to
nanochat [@nanogpt], which trains a model of GPT-2 capability in about two hours on an 8×H100 node and
ships a reduced CPU/MPS script [@nanochat]. torchtitan now spans pretraining to reinforcement learning in
one PyTorch-native codebase [@torchtitan]. Transformers describes itself as the model-definition layer that
training frameworks, inference engines and local runtimes build on [@transformers].

## Competing approaches

Scale and Apple Silicon columns are what each README or build document states. "Not stated" means the
documents read do not mention it, not that it fails. Rows without a key are outside the 12-repository
bound; their licence was read at the linked repository (LICENSE file or GitHub licence metadata).

| Framework | What it is for | Scale it targets | Apple Silicon | Licence |
|---|---|---|---|---|
| PyTorch [@pytorch] | Tensors, autograd, the substrate of most rows below [@paszke2019pytorch] | Laptop to cluster | Yes, MPS backend. Verified locally: bfloat16 and float16 autocast run, `torch.compile` runs on a linear layer, float64 tensors are refused, CUDA absent | BSD-3-Clause |
| JAX [@jax] | Array computation with composable transformations, compiled by XLA | GPU and TPU clusters | CPU yes; Apple GPU "experimental" | Apache-2.0 |
| MLX [@mlx] | NumPy-like array framework with lazy evaluation and unified memory | One Mac | Native, the only target | MIT |
| Transformers [@transformers] | Model definitions in PyTorch for inference and training | One machine; scale comes from the frameworks built on it | Through PyTorch; not exercised here | Apache-2.0 |
| [Tokenizers](https://github.com/huggingface/tokenizers) | Tokenizer training and encoding (README not read in this pass) | CPU | Not checked | Apache-2.0 |
| [TRL](https://github.com/huggingface/trl) | Post-training library (README not read in this pass) | Not checked | Not checked | Apache-2.0 |
| nanoGPT [@nanogpt] | Minimal GPT training: about 300 lines of model, 300 of loop | GPT-2 124M on 8×A100 40 GB in about 4 days | Yes, `--device=mps` | MIT |
| nanochat [@nanochat] | Minimal full pipeline: tokenizer, pretraining, fine-tuning, evaluation, inference | One GPU node, 8×H100 | Yes, reduced `runcpu.sh`; "You will not get strong results in this way" | MIT |
| LitGPT [@litgpt] | 20+ LLMs implemented from scratch, with pretrain, fine-tune and deploy commands | "1-1000+ GPUs/TPUs" | Not stated | Apache-2.0 |
| torchtitan [@torchtitan] | Composable FSDP2, tensor, pipeline, context and expert parallelism | Multi-GPU to large clusters; CUDA or ROCm builds | Not stated | BSD-3-Clause |
| Megatron-LM [@megatron-lm] | GPU-optimised building blocks and parallelism strategies (TP, PP, DP, EP, CP) | Hundreds to thousands of NVIDIA GPUs (README news: runs on 256 and on 12,288 GPUs) | Not stated; NVIDIA containers | BSD-3-Clause plus third-party sections |
| DeepSpeed [@deepspeed] | Distributed-training optimisation library (ZeRO family) | Multi-GPU clusters | README shows an Apple MPS CI job | Apache-2.0 |
| [NVIDIA NeMo](https://github.com/NVIDIA-NeMo/NeMo) | Scope not read at source; search results indicate the repository now centres on speech and that LLM training moved to sibling libraries | Not checked | Not checked | Apache-2.0 |
| MaxText [@maxtext] | JAX reference implementation for pretraining and post-training | "tens of thousands of chips" on Google Cloud TPUs and GPUs | Not stated | Apache-2.0 |
| [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | Configuration-driven fine-tuning (LoRA, QLoRA, full) | One to several GPUs | Not stated | Apache-2.0 |
| Unsloth [@unsloth] | Fine-tuning with reduced memory; also a desktop application | One GPU to multi-GPU | Yes, macOS and MLX listed | Apache-2.0 core; AGPL-3.0 Desktop and Studio |
| vLLM [@vllm] | High-throughput serving with PagedAttention [@kwon2023efficient] and continuous batching | GPU servers and clusters | Only as a hardware plugin | Apache-2.0 |
| [SGLang](https://github.com/sgl-project/sglang) | Serving framework for agentic workloads and RL rollouts | GPU and TPU clusters | Listed, through Metal and MLX | Apache-2.0 |
| llama.cpp [@llama-cpp] | LLM inference in C/C++ on the ggml library | One machine | Yes, Metal enabled by default on macOS | MIT |

Reading the table as choices rather than a catalogue:

- **Array framework on tier 0: PyTorch MPS or MLX.** PyTorch keeps one codebase across all four tiers and
  matches the reference implementations; MLX is designed for unified memory [@mlx]. Which is faster for
  training here is unmeasured: `core-mlx-vs-mps-throughput`.
- **Readable reference: nanochat or LitGPT.** nanochat is one opinionated pipeline [@nanochat]; LitGPT
  reimplements many published architectures without abstraction layers [@litgpt]. Transformers is the
  parity target because checkpoints are published against it [@transformers].
- **Distributed training: torchtitan, Megatron-LM, DeepSpeed or MaxText.** All four are open training code
  with a permissive licence [@torchtitan] [@megatron-lm] [@deepspeed] [@maxtext]. None is exercisable on tier 0 beyond a single-device smoke test; they are reading material until tier 2.
- **Local inference: llama.cpp or MLX** [@llama-cpp] [@mlx]. vLLM and SGLang target servers [@vllm].

## Known limits and controversies

- **"Open source" is contested as a label for weights.** The definition requires complete training code
  and data information [@osi2024open]; the survey finds most systems so labelled are open weight at best
  [@liesenfeld2024rethinking]. Interpretation, not a quoted finding: the Llama licences read above grant
  modification and redistribution but bind use to an acceptable-use policy and a user-count threshold,
  which is narrower than "use the system for any purpose".
- **Openness does not remove dependence.** Widder, Whittaker and West examine "models, data, labour,
  frameworks, and computational power" and conclude that "openness alone does not perturb the concentration
  of power in AI" [@widder2024why]. Only the abstract was read; the article is paywalled.
- **Derivative clauses reach distillation.** The Gemma terms and the DeepSeek-V3 model licence define
  derivatives to include models trained on a model's synthetic outputs, and the Llama licences impose a
  naming rule on models trained with outputs. A distillation experiment therefore inherits obligations
  that a fine-tune of a permissively licensed checkpoint does not.
- **A family name is not a licence.** Gemma 3 is under custom terms and Gemma 4 is tagged Apache-2.0;
  DeepSeek-V3 weights are under a custom agreement and DeepSeek-R1 under MIT; Mistral and Qwen publish both
  Apache-2.0 and `other` checkpoints.
- **Metadata is not the licence.** Hub licence tags are declared by the uploader. The GitHub licence
  detector returns `NOASSERTION` for PyTorch and Megatron-LM although both LICENSE files contain a
  three-clause BSD text; the Megatron-LM file adds Apache-2.0, MIT and BSD sections for third-party code
  [@megatron-lm]. Unsloth is Apache-2.0 for the core package and AGPL-3.0 for its desktop and studio
  components [@unsloth].
- **Open weights, undisclosed data.** Training and fine-tuning data are the element most often withheld
  [@liesenfeld2024rethinking]; a release that ships them is the exception [@groeneveld2024olmo].
- **Vendor numbers are not results.** Unsloth's "2× faster with 70% less VRAM" [@unsloth] and nanochat's
  time and cost figures [@nanochat] are the projects' own statements, not reproduced here.
- **Open questions** (not sourced, not to be read as facts): the operator coverage of the MPS backend for
  this lab's models; whether `torch.compile` gives any speed-up on MPS; how the Commission guidelines on
  the EU AI Act treat open-weight releases with custom licences, which was seen only in secondary
  commentary and belongs to axis 09; which of the `other`-tagged checkpoints allow modification.

## Experiments

Four tier-0 experiments are specified in `backlog.toml`. They test the tooling the other axes rely on, not
a modelling idea:

1. `core-mps-throughput-calibration` — measures tokens per second and peak memory for three model sizes and
   four precision and compilation settings. Every tier-0 wall-clock estimate in this repository depends on
   a throughput nobody has measured on this machine.
2. `core-gpt2-logit-parity` — loads a permissively licensed checkpoint into the lab's own GPT and compares
   logits with the Transformers implementation. It turns "we rebuilt the component" into a number.
3. `core-mlx-vs-mps-throughput` — the same model and batches in MLX and in PyTorch MPS.
4. `core-seed-determinism` — tests bitwise and statistical run-to-run reproducibility on CPU and MPS.

The thresholds in the hypotheses are planning thresholds chosen to be falsifiable; they are not
predictions derived from prior measurements. Experiments 2 and 3 need `transformers` and `mlx`, which are
not installed in this environment (verified locally); adding a dependency is a decision for the owner.

## Reference implementations

**Rebuildable and trainable independently on tier 0.**

- The model: nanoGPT's GPT is about 300 lines and loads the GPT-2 weights [@nanogpt]; LitGPT gives
  from-scratch versions of more recent architectures to read against [@litgpt].
- The training loop, optimizer and evaluation harness: plain PyTorch programs [@paszke2019pytorch];
  nanochat shows all stages in one repository, including a tokenizer [@nanochat].
- Small-scale pretraining, 10M to 124M parameters, in float32 or bfloat16 on MPS (precision support
  verified locally; throughput unmeasured).
- Forward parity with published weights for any permissively licensed checkpoint that fits in memory.
- Fine-tuning of small open-weight models: [mlx-lm](https://github.com/ml-explore/mlx-lm) documents `lora`,
  `dora` and `full` fine-tuning types and QLoRA on quantized models (MIT, LICENSE file read; not run here).
- Local inference of quantized open-weight checkpoints through llama.cpp [@llama-cpp] or MLX [@mlx].

**Rebuildable as code, trainable only with rented compute.**

- A model of GPT-2 capability: about four days on 8×A100 40 GB with nanoGPT [@nanogpt], about two hours on
  8×H100 with nanochat [@nanochat].
- Anything needing more than one device. FSDP, tensor, pipeline and expert parallelism can be read in
  torchtitan [@torchtitan] and Megatron-LM [@megatron-lm] but need at least two CUDA or ROCm devices to
  run; tier 0 has one MPS device.

**Not rebuildable independently.**

- The published open-weight models themselves. Where training data is withheld, which is the usual case
  [@liesenfeld2024rethinking], $T$ cannot be re-evaluated whatever the compute. Where data and code are
  released [@groeneveld2024olmo], the obstacle is compute alone.
- Frontier-scale training runs: the Megatron-LM README reports runs on 256 and on 12,288 GPUs
  [@megatron-lm].
- The layers underneath: the framework and the accelerator stack are dependencies, not components one
  rewrites [@widder2024why]. Axis 07 covers how far down kernels can be rebuilt.

A tier-0 reimplementation that matches a reference shows the mechanism is understood. It does not show
that the performance of the released model could be reproduced.

## Metrics

- **Openness vector** of a release: per component, closed / partial / open, on the 17 components of
  [@white2024model] or the 14 dimensions of [@liesenfeld2024rethinking]; never reported as a single label.
- **Licence class** of a checkpoint: permissive, custom or restricted, with the text read, the date read,
  and whether derivatives defined by the licence include models trained on outputs.
- **Parity**: maximum absolute logit difference and argmax agreement against the reference implementation,
  per device and dtype.
- **Determinism**: number of differing tensors between same-seed runs; absolute difference in validation
  loss.
- **Throughput and memory**: training tokens per second after warm-up; peak memory reported by the backend.
- **Rebuild cost**: wall-clock hours and dollars to reach a stated target on a stated tier.

## Skills required

- Reading licence texts closely: grant, redistribution conditions, definition of derivative, use policy,
  termination.
- PyTorch internals at the level of dtypes, autocast, device placement and state dictionaries, enough to
  load foreign checkpoints and explain a parity failure.
- A second array framework (MLX or JAX) well enough to port a model and a training loop.
- Benchmark hygiene: warm-up, synchronisation before timing, fixed seeds, reporting variance.
- Reading distributed-training code (sharding, parallelism dimensions) without being able to run it.
- Reproducibility practice: pinned versions, recorded seeds and environment, checksums of data and weights.

## Compute and cost

All figures are estimates. Assumed planning throughputs on MPS, to be replaced by the result of
`core-mps-throughput-calibration`: 50,000 tokens/s at 10M parameters, 20,000 at 30M, 5,000 at 124M; 5,000
tokens/s at 10M parameters on CPU. None of these is a measurement.

| Experiment | Tokens | State memory ($16N$ bytes) | Time at assumed throughput | Bound in `backlog.toml` |
|---|---|---|---|---|
| `core-mps-throughput-calibration` | 3 sizes × 4 settings × 220 steps × (16 × 512) = 21,626,880 | 124M × 16 B = 1.98 GB | 7,208,960 tokens per size: 1,442 s + 360 s + 144 s = 0.54 h | 1.0 h, 12 GB |
| `core-gpt2-logit-parity` | 64 × 1,024 = 65,536, forward only | two float32 copies: 2 × 124M × 4 B = 0.99 GB | minutes | 0.1 h, 4 GB |
| `core-mlx-vs-mps-throughput` | 2 runs × 1,000 steps × (16 × 512) = 16,384,000 | 30M × 16 B = 0.48 GB | 16,384,000 / 20,000 = 819 s = 0.23 h | 0.5 h, 6 GB |
| `core-seed-determinism` | 4 runs × 1,000 steps × (16 × 256) = 16,384,000 | 10M × 16 B = 0.16 GB | MPS 8,192,000 / 50,000 = 164 s; CPU 8,192,000 / 5,000 = 1,638 s; total 0.50 h | 0.75 h, 3 GB |

Memory bounds are set several times above the state memory because activation memory is not estimated.
The time bounds carry a margin of about two over the arithmetic. Cost is $0 for all four: they run on tier
0, with electricity ignored.

**What fits on tier 0, weights only.** From the bf16 column above: the listed checkpoints with at most
31.3 billion tensor elements (Gemma 4 31B, 62.5 GB) are under 64 GB in bfloat16, but 48 GB and above leaves little or nothing for
activations, the KV cache and the operating system. At 4 bits per parameter the weights are $N/2$ bytes:
35.3 GB for Llama 3.3 70B, 54.3 GB for Llama 4 Scout, 342 GB for DeepSeek-V3. Whether a given quantized
file loads and runs acceptably was not tested. Full float32 fine-tuning at $16N$ bytes reaches 64 GB at
$N = 4.0$ billion parameters before activations, so full fine-tuning on tier 0 is realistic only well below
that.

**Beyond tier 0.** nanochat's README prices its two-hour 8×H100 run at about $48, using its own assumed
rate of about $3 per GPU-hour: 8 × 3 × 2 = $48 [@nanochat]. That rate is the README's assumption, not a
quoted market price, and it is the only dollar figure in this axis. nanoGPT's GPT-2 124M reproduction is
8 GPUs × 96 h = 768 A100-hours [@nanogpt]; no rate is assumed for it here.
