# Axis 07 — GPU kernels and ML systems

State of the art as of 2026-12-20. This is a documentation and literature survey: it contains no kernel code.

**Reliability caveat.** The model that wrote this survey has deliberately limited training in accelerator-kernel
optimisation. Every number below was read in the cited source during this session; anything not read in a source
is marked **Open question**. Treat the open questions as the to-do list for whoever picks this axis up.

**Local constraint.** Tier 0 is an Apple M5 Max (64 GB unified memory, PyTorch 2.11 on MPS). It has no CUDA, and
Triton lists only Linux with NVIDIA GPUs of compute capability 8.0+ or AMD GPUs on ROCm 6.2+, with CPUs "under
development" [@triton]. The brief's deliverable (Triton kernels benchmarked against PyTorch and reference kernels)
therefore cannot be produced on this machine; it needs a rented NVIDIA GPU (tier 1).

## Foundations

### Two ceilings: compute and bandwidth

Notation used in this file. A kernel performs $W$ floating-point operations and moves $Q$ bytes across the slowest
memory boundary it touches, on a device with peak throughput $\pi$ (FLOP/s) and bandwidth $\beta$ (bytes/s) at
that boundary. Then

$$T \;\ge\; \max\!\left(\frac{W}{\pi},\; \frac{Q}{\beta}\right), \qquad I = \frac{W}{Q}\ \text{(arithmetic intensity)},$$

and the kernel is bandwidth-bound when $I < \pi/\beta$. This is the roofline argument; FlashAttention-4 is built
on such an analysis [@zadouri2026flashattention], and NVIDIA's guide recommends, as a high-priority practice,
measuring every optimisation by its effective bandwidth [@nvidia2026cuda-best-practices]. The original roofline paper is not in `papers.toml`
(12-paper bound).

Worked example with sourced A100 figures: FP16/BF16 matrix multiplication peaks at 312 TFLOP/s on Tensor Cores
against 19.5 TFLOP/s for non-matmul FP32 [@dao2023flashattention], and high-bandwidth memory (HBM) delivers
1.5–2.0 TB/s [@dao2022flashattention]. So $\pi/\beta \approx 312/2.0$ to $312/1.5 = 156$–$208$ FLOP/byte for
matmul work. An elementwise `a*b+c` on float32 does 2 FLOPs per 16 bytes moved, $I = 0.125$ FLOP/byte: three
orders of magnitude below the knee. That arithmetic is ours, not the papers', but it is the short answer to the
brief's question "why do memory accesses so often determine performance": most non-GEMM operators have an
arithmetic intensity far below what the hardware can feed, so the only lever is moving fewer bytes — which is
what fusion and tiling do.

### The CUDA execution model

A kernel is launched as a grid of thread blocks; all blocks of a grid have the same size, all threads of a block
run on one streaming multiprocessor (SM), and blocks may run in any order, in parallel or in series
[@nvidia2026cuda-programming]. Inside a block, threads are grouped into warps of 32 that execute in a
single-instruction multiple-threads (SIMT) fashion: threads on the other side of a branch are masked off while
the rest run [@nvidia2026cuda-programming]. Hence block sizes should be a multiple of 32
[@nvidia2026cuda-programming], and divergent execution paths inside a warp are a high-priority thing to avoid
[@nvidia2026cuda-best-practices].

Memory, from fastest and smallest to slowest and largest: a per-SM register file holding thread-local variables;
shared memory, allocated per thread block and visible to all its threads; a per-SM L1 cache that shares one
"unified data cache" with shared memory (the split is configurable at run time); an L2 cache shared by all SMs;
and global memory, the DRAM attached to the GPU [@nvidia2026cuda-programming]. On an A100 the on-chip SRAM is
192 KB per SM across 108 SMs with an estimated 19 TB/s bandwidth, against 40–80 GB of HBM at 1.5–2.0 TB/s
[@dao2022flashattention]: an order of magnitude faster, many orders of magnitude smaller.

Limits that are uniform across the compute capabilities listed in the guide (7.5 to 12.x): at most 1024 threads
per block, warp size 32, 64 K 32-bit registers per SM, at most 255 registers per thread, 32 shared-memory banks
[@nvidia2026cuda-programming]. **Open question:** the per-capability rows (resident warps per SM, shared memory
per SM, supported Tensor Core data types) did not extract cleanly from the table in this session; re-read the
"Compute Capabilities" appendix before relying on a specific value for a specific GPU.

### Coalescing and bank conflicts

Global-memory loads and stores issued by the threads of one warp are merged by the device into as few
transactions as possible; on compute capability 6.0+ the count is the number of 32-byte transactions needed to
serve the warp [@nvidia2026cuda-best-practices]. If thread $k$ reads word $k$ of an aligned array, 32 four-byte
words cost four transactions. A stride of 2 halves load/store efficiency, and efficiency keeps falling with the
stride until 32 threads trigger 32 separate segments [@nvidia2026cuda-best-practices]. On a Tesla V100 the
guide's aligned copy reaches about 790 GB/s, against a theoretical bandwidth of 898 GB/s computed from the memory
clock and interface width [@nvidia2026cuda-best-practices].

Shared memory is split into 32 banks, successive 32-bit words mapping to successive banks; accesses to distinct
banks are served simultaneously, accesses to different addresses in the same bank are serialised
[@nvidia2026cuda-best-practices]. The guide's $C = AA^{\top}$ example on a V100 prices both effects: 12.8 GB/s
when the transposed operand is read with a stride from global memory, 140.2 GB/s once the reads are coalesced
through a shared-memory tile, 199.4 GB/s once the tile is padded to remove bank conflicts
[@nvidia2026cuda-best-practices]. A 15× difference from access pattern alone, at constant FLOP count.

### Occupancy and register pressure

$$\text{occupancy} = \frac{\text{active warps per SM}}{\text{maximum active warps per SM}}$$

[@nvidia2026cuda-best-practices]. Registers are allocated to a whole block at once, so a kernel that uses many
registers per thread fits fewer blocks on an SM. On compute capability 7.0 an SM has 65,536 registers and at
most 2048 resident threads, so 100% occupancy requires at most $65536/2048 = 32$ registers per thread; the guide's
example is a kernel using 37 registers per thread, which reaches 75% occupancy (12 blocks) with 128-thread blocks
and 63% (4 blocks) with 320-thread blocks [@nvidia2026cuda-best-practices]. **Open question:** naive division
gives $\lfloor 65536/(37\cdot128)\rfloor = 13$ and $\lfloor 65536/(37\cdot320)\rfloor = 5$ blocks, not 12 and 4,
so register allocation has a granularity the simple formula misses; we did not read the rounding rule. Use the
occupancy calculator in Nsight Compute or the occupancy API rather than hand arithmetic
[@nvidia2026cuda-best-practices].

Occupancy is a means, not a goal: the guide ranks "enough active threads to hide latency" as a medium-priority
practice, below coalescing and below preferring shared over global memory [@nvidia2026cuda-best-practices]. FlashAttention-3 deliberately gives matmul warps more registers than
data-loading warps [@shah2024flashattention], and FlashAttention-4 moves accumulators out of registers into a
dedicated tensor memory to relieve register pressure and allow larger tiles [@zadouri2026flashattention].

### GEMM and Tensor Cores

For $A \in \mathbb{R}^{M\times K}$, $B \in \mathbb{R}^{K\times N}$, $C_{ij} = \sum_k A_{ik}B_{kj}$ costs $2MNK$
FLOPs and reads $(MK + KN)$ elements if each is read once. The naive kernel re-reads operands from global memory
for every output element; the blocked kernel assigns one tile of $C$ to one thread block (CUDA) or one program
instance (Triton) and walks $K$ in blocks, accumulating in fast storage [@nvidia2026cuda-best-practices]
[@triton]. On a V100, staging tiles of $A$ and then $B$ in shared memory takes the guide's $C = AB$ kernel from
119.9 to 144.4 to 195.5 GB/s, and the guide states the gain comes from avoiding redundant global transfers, not
from coalescing [@nvidia2026cuda-best-practices].

Tensor Cores are the matrix-multiply units of NVIDIA GPUs; on an A100 they make a matmul FLOP up to 16× cheaper
than any other FLOP (312 vs 19.5 TFLOP/s) [@dao2023flashattention]. Their per-SM throughput doubled from Hopper
to Blackwell (4096 to 8192 BF16 MMA operations per clock) while shared-memory read bandwidth (128 bytes per
clock per SM) and the exponential unit (16 operations per clock per SM) did not move
[@zadouri2026flashattention]. The consequence for kernel design: after the GEMM is on Tensor Cores, everything
that is *not* a GEMM becomes the bottleneck.

### Tiled attention and the online softmax

For one head with $Q, K, V \in \mathbb{R}^{N\times d}$:

$$S = QK^{\top} \in \mathbb{R}^{N\times N}, \qquad P = \mathrm{softmax}(S)\ \text{(row-wise)}, \qquad O = PV \in \mathbb{R}^{N\times d}.$$

Standard implementations write $S$ and $P$ to HBM, $O(N^2)$ memory [@dao2022flashattention]. The softmax of a
row can instead be accumulated block by block. For $x \in \mathbb{R}^{B}$ define

$$m(x) = \max_i x_i, \quad f(x) = \big[e^{x_1 - m(x)}, \dots, e^{x_B - m(x)}\big], \quad \ell(x) = \sum_i f(x)_i, \quad \mathrm{softmax}(x) = f(x)/\ell(x),$$

and for a concatenation $x = [x^{(1)}\ x^{(2)}]$:

$$m(x) = \max\big(m(x^{(1)}), m(x^{(2)})\big), \qquad \ell(x) = e^{m(x^{(1)}) - m(x)}\,\ell(x^{(1)}) + e^{m(x^{(2)}) - m(x)}\,\ell(x^{(2)})$$

[@dao2022flashattention]. Carrying $(m, \ell)$ per row is enough to process $K, V$ in blocks of $B_c$ rows and
$Q$ in blocks of $B_r$ rows that fit in SRAM of size $M$, with $B_c = \lceil M/4d \rceil$ and
$B_r = \min(\lceil M/4d \rceil, d)$ [@dao2022flashattention]. The result is exact, costs $O(N^2 d)$ FLOPs and
$O(N)$ extra memory, and changes the number of HBM accesses from $\Theta(Nd + N^2)$ to
$\Theta(N^2 d^2 M^{-1})$ for $d \le M \le Nd$; no exact algorithm does asymptotically better over that whole
range of $M$ [@dao2022flashattention]. The backward pass stores only $O$ and the softmax statistics and
recomputes $S$ and $P$ block by block: more FLOPs, fewer HBM accesses, faster [@dao2022flashattention].

### KV cache as a memory-allocation problem

During autoregressive decoding every layer keeps one key and one value vector per past token, so a sequence of
$n$ tokens holds $2 \cdot L \cdot h \cdot b \cdot n$ bytes for $L$ layers, hidden size $h$ and $b$ bytes per
element (our formula, from the definition). The vLLM paper puts this at about 800 KB per token for OPT-13B, so
up to 1.6 GB for a 2048-token request [@kwon2023efficient]. Output length is unknown at admission, so a
contiguous allocator must reserve for the maximum: the waste is $n_{\max} - n$ slots per sequence. With paging,
a sequence owns $\lceil n/B \rceil$ blocks of $B$ tokens allocated on demand, mapped by a block table from
logical to physical blocks, so the waste is below $B$ slots per sequence [@kwon2023efficient].

### Parallelism across GPUs

Symbols: $b$ microbatch size, $s$ sequence length, $h$ hidden size, $a$ attention heads, $t$ tensor-parallel
degree, $p$ pipeline stages, $m$ microbatches per batch, $v$ model chunks per device.

- **Tensor parallelism** splits each layer across $t$ GPUs. Cost: two all-reduces forward and two backward per
  transformer layer per microbatch, $8bsh\,\frac{t-1}{t}$ per device per layer [@narayanan2021efficient].
- **Pipeline parallelism** splits the layers into $p$ consecutive stages that exchange $bsh$ point-to-point per
  microbatch in each direction. Devices idle while the pipeline fills and drains; the idle time relative to ideal
  compute time is $\frac{p-1}{m}$, or $\frac{1}{v}\cdot\frac{p-1}{m}$ with the interleaved schedule, at the price
  of $v$ times more communication [@narayanan2021efficient].
- **Sequence parallelism** partitions along $s$ the layer norms and dropouts that tensor parallelism leaves
  replicated. Activation memory per layer goes from $sbh\,(34 + 5\frac{as}{h})$ without parallelism, to
  $sbh\,(10 + \frac{24}{t} + 5\frac{as}{ht})$ with tensor parallelism, to $\frac{sbh}{t}(34 + 5\frac{as}{h})$
  with both. The all-reduces become all-gather/reduce-scatter pairs of equal bandwidth
  [@korthikanti2022reducing].
- **Expert parallelism** places different experts of a mixture-of-experts layer on different GPUs. Each layer
  needs an all-to-all to dispatch tokens to their experts and a second one to bring results back; per-GPU send
  volume per all-to-all is about $T K h\,\frac{EP-1}{EP}$ for $T$ local tokens, top-$K$ routing and expert-parallel
  degree $EP$ [@yan2026scalable]. The MoE architecture itself belongs to axis 03.

## Founding papers

- **Triton (2019)** introduced a language and compiler built around *tiles* — statically shaped
  multi-dimensional sub-arrays — instead of individual threads [@tillet2019triton]. The Triton in use today is a
  Python-embedded language whose repository still asks to cite this paper [@triton]; the 2019 paper describes a
  C-like front end, so read it for the idea and the repository documentation for the current language.
- **FlashAttention (2022)** made the IO-aware argument above and backed it with a CUDA kernel: 3× on GPT-2 at
  sequence length 1K and a 15% end-to-end gain on BERT-large over the MLPerf 1.1 record [@dao2022flashattention].
  Its own limitations section is the research agenda of this axis: each attention variant needs a hand-written
  CUDA kernel that may not transfer across GPU generations, and the multi-GPU IO analysis is left open
  [@dao2022flashattention].
- **PagedAttention / vLLM (2023)** measured that existing serving systems kept only 20.4%–38.2% of KV-cache
  memory filled with token state, and replaced contiguous reservation with 16-token blocks, a block table,
  reference counts and copy-on-write for shared prefixes; reported gain 2–4× throughput at similar latency
  [@kwon2023efficient].
- **Megatron-LM at scale (2021)** composed tensor, pipeline and data parallelism: 1 trillion parameters on 3072
  A100 GPUs at 502 petaFLOP/s, 52% of theoretical peak per GPU, with the rule of thumb: tensor parallelism up to
  the number of GPUs in a server, pipeline parallelism across servers [@narayanan2021efficient]. The 2019
  Megatron-LM paper that introduced tensor parallelism is left out of `papers.toml` by the 12-paper bound.
- **Sequence parallelism and selective recomputation (2022)**: about 5× less activation memory and 29–32% higher
  throughput than full recomputation, by recomputing only the attention core (large activations, few FLOPs)
  [@korthikanti2022reducing].
- **The CUDA guides** are the primary source for the execution model and for coalescing, bank conflicts and
  occupancy [@nvidia2026cuda-programming] [@nvidia2026cuda-best-practices].

Not included for lack of room: Goto and van de Geijn's "Anatomy of High-Performance Matrix Multiplication"
(the CPU-side foundation of blocked GEMM), which we did not open in this session.

## Recent advances

**FlashAttention-2 (2023, ICLR 2024).** Three changes: fewer non-matmul FLOPs (the running output is no longer
rescaled at every block, only once at the end; the backward pass stores the single statistic
$L = m + \log \ell$); parallelism over the sequence length as well as batch and heads, because long sequences
come with small batches and leave SMs idle; and splitting $Q$ rather than $K, V$ across the warps of a block to
cut shared-memory traffic. Fully masked blocks are skipped under a causal mask, worth about 1.7–1.8×. Result:
about 2× over FlashAttention, 50–73% of theoretical maximum FLOP/s on A100 forward, up to 225 TFLOP/s per A100
(72% model FLOPs utilisation) in end-to-end GPT-style training. Block sizes of {64, 128} × {64, 128} are tuned by
hand per head dimension [@dao2023flashattention].

**FlashAttention-3 (2024, NeurIPS 2024).** FlashAttention-2 reached only 35% utilisation on H100, against 80–90%
for tuned GEMM kernels. The redesign uses Hopper's asynchronous instructions: producer warps issue memory copies
into a circular shared-memory buffer while consumer warps compute (warp specialisation); the second matmul of
iteration $j$ overlaps the softmax of iteration $j+1$; FP8 is made usable by per-block quantisation scales and by
multiplying $Q$ and $K$ by a random orthogonal matrix, which spreads outliers and leaves $QK^{\top}$ unchanged.
Reported: 1.5–2.0× over FlashAttention-2 on H100, up to 740 TFLOP/s in FP16 (75% utilisation), close to
1.2 PFLOP/s in FP8, and 2.6× lower FP8 numerical error than a baseline. The ablation at one shape gives
661 TFLOP/s with everything, 582 without matmul–softmax pipelining, 570 without warp specialisation
[@shah2024flashattention].

**FlashAttention-4 (2026).** On Blackwell, Tensor Core throughput doubled while shared-memory bandwidth and the
exponential unit did not, so shared-memory traffic and exponentials exceed matmul time by 25–60% for typical
workloads. The answers: a pipeline that overlaps Tensor Core work with softmax across two output tiles; an
exponential computed in software on FMA units for part of each row, alongside the hardware unit; rescaling the
online softmax only when the running maximum grows past a threshold; tensor memory for accumulators; and a mode
in which a pair of thread blocks executes one matmul so each stages half an operand. Reported on B200 in BF16:
up to 1613 TFLOP/s (71% utilisation), up to 1.3× over cuDNN 9.13 and 2.7× over Triton. A deterministic backward
mode runs at up to 75% of the non-deterministic speed [@zadouri2026flashattention].

**Kernel languages moved to Python.** FlashAttention-4 is written entirely in CuTe-DSL, a Python-embedded
language the authors describe as isomorphic to CUTLASS C++, which lowers to PTX; they report single-kernel
compile times falling from 55 s to 2.5 s (forward) and 45 s to 1.4 s (backward) against the C++ template version
[@zadouri2026flashattention]. NVIDIA's own guide now documents *tile kernels* next to SIMT kernels: the
programmer writes block-level load/compute/store code and the compiler maps it to threads, Tensor Cores and the
memory-copy unit; a Python front end (cuTile) and a C++ front end (CUDA Toolkit 13.3 onward) share one compiler
back end, and tile and SIMT kernels can coexist in one program [@nvidia2026cuda-programming]. Triton's
documentation in turn adds Gluon, described as a lower-level programming model, and its tutorials now cover FP8
and block-scaled matrix multiplication and AMD targets [@triton].

**Quantisation kernels.** FLUTE is a GEMM for lookup-table (non-uniform) quantised weights, built on offline
weight restructuring, a lookup table held in shared memory, and Stream-K work partitioning. It targets the
memory-bound decode regime: 2–4× faster than existing GEMM kernels at batch size below 32 with group size 128,
1.5–2× end-to-end. It is tuned for Ampere and loses ground at larger batch sizes [@guo2024fast].

**MoE training throughput.** NVIDIA's Megatron Core report names three coupled walls — memory, communication,
compute efficiency — and the matching tools: fine-grained recomputation and offloading; optimised token
dispatchers and communication/computation overlap; grouped GEMM, kernel fusion and CUDA Graphs. "Parallel
Folding" decouples the parallelism layout of attention layers from that of MoE layers. Reported: 1,233 and 1,048
TFLOPS per GPU on GB300 and GB200 for DeepSeek-V3-685B, 974 and 919 for Qwen3-235B [@yan2026scalable]. This is a
vendor technical report, not peer-reviewed.

**Engines.** The FlashAttention repository now ships FlashAttention-3 as a beta for H100/H800 and
FlashAttention-4 as a separate package for Hopper and Blackwell, plus AMD back ends (Composable Kernel, and
Triton) [@flash-attention].

## Competing approaches

| Question | Option A | Option B | What the sources say |
|---|---|---|---|
| How to write a kernel | Thread-level: CUDA C++ / CuTe-DSL, explicit warps, shared memory, hardware instructions | Tile-level: Triton, CUDA Tile, compiler chooses the thread mapping | Hand-written wins on the newest hardware: FlashAttention-3 is up to 1.5× faster than a Triton FlashAttention-2 on H100 [@shah2024flashattention]; FlashAttention-4 is 2.1–2.7× faster than Triton on B200 [@zadouri2026flashattention]. Tile-level is competitive on plain GEMM: the single run printed in the Triton matmul tutorial (hardware not stated on the page) shows 217.53 vs 218.95 TFLOP/s against cuBLAS at 4096² FP16, but 184.37 vs 220.75 at 2048² [@triton]. |
| Write or call | Custom fused kernel | Vendor library (cuBLAS, cuDNN) | The margin over the vendor is thin and temporary: FlashAttention-4 leads cuDNN 9.13 by 1.1–1.3×, and the paper reports newer cuDNN versions adopted its techniques and perform similarly [@zadouri2026flashattention]. |
| KV-cache layout | Contiguous, reserved for the maximum length | Paged blocks with a block table | Paging costs 20–26% attention-kernel latency and buys 2–4× serving throughput; the advantage shrinks when the workload is compute-bound [@kwon2023efficient]. |
| Recovering from KV eviction | Swap blocks to CPU RAM | Recompute from tokens | Recomputation overhead is independent of block size and never above 20% of swapping latency; the two are comparable for block sizes 16–64 [@kwon2023efficient]. |
| Splitting a model across GPUs | Tensor parallelism: all-reduce inside every layer | Pipeline parallelism: point-to-point between stages, with a bubble | Tensor parallelism inside a server (fast links), pipeline across servers [@narayanan2021efficient]. |
| Saving activation memory | Full recomputation (checkpoint every layer) | Selective recomputation + sequence parallelism | Overhead falls from 39% to 4% on one layer of a 22B model [@korthikanti2022reducing]. |
| Low-bit weights at inference | Uniform quantisation with standard integer GEMM | Lookup-table quantisation with a dedicated kernel | FLUTE makes the non-uniform case fast only in the memory-bound, small-batch regime [@guo2024fast]. Quantisation *methods* belong to another axis; this axis only covers the kernel. |

## Known limits and controversies

- **Kernels do not port across GPU generations.** FlashAttention-2 dropped to 35% utilisation on H100
  [@shah2024flashattention]; FlashAttention-3 does not run on B200 at all [@zadouri2026flashattention];
  FlashAttention-3 needs H100/H800 and CUDA 12.3+ [@flash-attention]. Any number in this file is a statement
  about one kernel on one GPU.
- **Published numbers move between versions.** FlashAttention-2's abstract says its predecessor reaches 25–40% of
  peak FLOP/s while its introduction says 30–50% [@dao2023flashattention]. The arXiv version of FlashAttention-3
  reports 740 TFLOP/s and 75% utilisation [@shah2024flashattention]. **Open question:** a search result
  attributed 840 TFLOP/s (85%) and 1.3 PFLOP/s FP8 to the NeurIPS proceedings version, and 2.4× instead of 2.7×
  over Triton to the MLSys listing of FlashAttention-4; we did not open either page. FlashAttention-4's appendix
  names a "B100" where the body says B200 [@zadouri2026flashattention].
- **Utilisation is not one number.** Kernel-level "percent of theoretical maximum" (FlashAttention papers),
  model FLOPs utilisation and hardware FLOPs utilisation (56.3% vs 57.0% on the same 1T-parameter run
  [@korthikanti2022reducing]) are different ratios with different numerators. Never compare them across papers.
- **Vendor-reported results.** The MoE throughput numbers come from a technical report whose corresponding
  addresses are at nvidia.com, measured on that vendor's GB200/GB300 systems, and it is not peer-reviewed
  [@yan2026scalable]. We did not look for an independent reproduction. **Open question:** we did not check
  author affiliations for the FlashAttention-3 and -4 papers.
- **PagedAttention's baselines.** Orca is not public and was re-implemented by the vLLM authors; the largest model
  was evaluated on 15-minute traces; the authors state paging may not help compute-bound or static-shape
  workloads [@kwon2023efficient].
- **Low precision is unsettled.** The effect of FP8 attention on large-scale training is listed as future work
  [@shah2024flashattention]; FlashAttention-4's software exponential has about 600× the FP32-level error of the
  hardware unit, argued negligible after BF16 rounding [@zadouri2026flashattention].
- **Determinism costs speed**: the deterministic backward pass serialises reductions and reaches at most 75% of
  the non-deterministic speed [@zadouri2026flashattention].
- **Inference is under-served by the attention-kernel line.** FlashAttention-3 lists LLM inference as future
  work [@shah2024flashattention]; decode is memory-bound rather than compute-bound [@guo2024fast].
- **Open question — what transfers to Apple GPUs.** We read no primary source on the Metal execution model in
  this session. Whether Apple GPUs have analogues of warps, bank conflicts or occupancy limits, and whether MPS
  or MLX matrix multiplication uses a dedicated matrix unit, is unknown to us. Tier-0 experiments can
  demonstrate fusion and tiling as *mechanisms*; they cannot validate CUDA-specific tuning.
- **Open question — PyTorch custom operators.** The brief lists them; we read no PyTorch documentation on the
  current custom-operator API in this session. Two verified facts only: FlashAttention is distributed as a
  compiled extension requiring CUDA 12.0+ and PyTorch 2.2+ [@flash-attention], and the local PyTorch 2.11 exposes
  a `torch.mps.compile_shader` attribute (checked by introspection, not by documentation).
- **Open question — warp scheduling.** The brief lists it; beyond "no guarantee of scheduling between thread
  blocks" [@nvidia2026cuda-programming] we found no primary description of the warp scheduler.

## Experiments

Six proposals in `backlog.toml`. All are operator benchmarks or simulations: no model is trained, so
`parameters = 0`, and `tokens` is the number of sequence positions processed, where that is meaningful.

| id | tier | what it demonstrates | runs on this Mac? |
|---|---|---|---|
| `kern-roofline-apple-gemm` | 0 | GEMM is compute-bound, elementwise work is bandwidth-bound | yes (PyTorch MPS, CPU; MLX after adding the dependency) |
| `kern-mlx-fused-softmax` | 0 | fusing an op chain into one Metal kernel removes memory passes | yes, needs `mlx` (not installed today) |
| `kern-tiled-attention-memory` | 0 | the online softmax is exact and removes the $N^2$ memory term | yes (PyTorch MPS / CPU) |
| `kern-paged-kv-allocator` | 0 | paging removes reservation waste in the KV cache | yes (pure CPU simulation) |
| `kern-triton-matmul-autotune` | 1 | Triton blocked GEMM, grouped ordering and autotuning vs the vendor GEMM | **no** — rented NVIDIA GPU |
| `kern-triton-attention-vs-flash` | 1 | Triton fused attention vs FlashAttention-2 vs naive attention | **no** — rented NVIDIA GPU |

The MLX route exists because MLX documents a custom Metal kernel API: the kernel body is passed as a source
string, launched over a grid subdivided into thread groups, and can be paired with a custom function for
gradients; the documentation's own grid-sample example reports 55.7 ms to 6.7 ms on an M1 Max [@mlx].

Left out by the six-experiment bound: any multi-GPU experiment (tensor vs pipeline parallelism needs tier 2;
the formulas above let us compute the envelope first), a quantisation kernel, and a FlashAttention-3/4
reproduction (needs H100 or B200, tier 3).

Scale warning, stated once for all six: a consumer GPU or an Apple GPU demonstrates the mechanism. It does not
reproduce the published utilisation figures, which were measured on A100, H100 and B200 with kernels tuned per
architecture.

## Reference implementations

- **Triton** — language, compiler and tutorials (vector addition, fused softmax, matrix multiplication,
  low-memory dropout, layer normalisation, fused attention, group GEMM, persistent matmul, block-scaled matmul).
  MIT licence, Linux only [@triton].
- **flash-attention** — the official kernels: CUDA C++ FlashAttention-2 for Ampere, Ada and Hopper, the `hopper/`
  FlashAttention-3 beta, FlashAttention-4 in CuTe-DSL. BSD-3-Clause [@flash-attention].
- **vLLM** — the PagedAttention serving engine. Apache-2.0 [@vllm].
- **MLX** — array framework for Apple silicon with custom Metal kernels; the tier-0 substitute for a kernel
  language. MIT [@mlx].

Left out by the four-repository bound: Megatron-LM (the reference for every parallelism scheme above, named as
open source in [@narayanan2021efficient]), CUTLASS, and FLUTE's kernel repository.

## Metrics

- **Throughput in FLOP/s and percent of device peak.** For GEMM, $2MNK$ per call. For attention, the convention
  of the FlashAttention-2 paper: $4 \cdot N^2 \cdot d \cdot \text{heads}$ forward, halved under a causal mask,
  backward counted as 2.5× forward [@dao2023flashattention]. Always state the dtype and which peak is the
  denominator.
- **Effective bandwidth (GB/s)**: $((B_r + B_w)/10^9)/\text{time}$ with $B_r$, $B_w$ the bytes read and written
  per kernel; compare it with the device's theoretical bandwidth [@nvidia2026cuda-best-practices].
- **Occupancy, registers per thread, shared memory per block**, read from the compiler and profiler rather than
  estimated [@nvidia2026cuda-best-practices].
- **Peak memory** against the $O(N^2)$ baseline, and **numerical error** against a reference: max absolute error
  for exact kernels, RMSE for low-precision ones (FP8: 9.1e-3 vs 2.4e-2 baseline [@shah2024flashattention]).
- **Model and hardware FLOPs utilisation** for end-to-end training [@korthikanti2022reducing].
- **Serving**: sustained request rate at a fixed latency target, and fraction of KV-cache memory that holds token
  state [@kwon2023efficient].
- **Communication volume per layer** for each parallelism scheme, computed from the formulas in Foundations
  before any run [@narayanan2021efficient] [@yan2026scalable].
- **Compile time**, which bounds iteration speed on kernels [@zadouri2026flashattention].
- **Benchmark hygiene** (our rule, not a sourced claim): synchronise the device before stopping the clock, discard
  warm-up and compilation calls, report the median of a stated number of repetitions, and record GPU model,
  driver, library versions and the chosen block sizes.

## Skills required

1. Computer architecture: memory hierarchy, caches, bandwidth versus latency, roofline reasoning.
2. The CUDA model: grids, blocks, warps, SIMT divergence, shared memory, registers, occupancy
   [@nvidia2026cuda-programming] [@nvidia2026cuda-best-practices].
3. Numerical linear algebra at the level of blocked GEMM; floating-point formats (FP32, FP16, BF16, FP8) and
   error analysis of a streaming softmax.
4. One tile-level kernel language (Triton) well enough to read its tutorials and its autotuner [@triton]; reading
   knowledge of a thread-level one (CUDA C++ or CuTe-DSL) to follow the FlashAttention sources
   [@flash-attention].
5. Profiling and benchmarking discipline on GPUs (asynchronous execution, warm-up, variance).
6. Metal Shading Language basics, for tier-0 kernels through MLX [@mlx].
7. Operating-system memory management (paging, copy-on-write, fragmentation), for inference engines
   [@kwon2023efficient].
8. Collective communication patterns (all-reduce, all-gather, reduce-scatter, all-to-all) and their volume
   formulas [@narayanan2021efficient] [@korthikanti2022reducing] [@yan2026scalable].

## Compute and cost

All figures are estimates. No model is trained in this axis's backlog; cost is rental time only.

**Assumption, not a sourced fact:** a rented 24 GB consumer-class NVIDIA GPU (Ampere or newer, as Triton
requires [@triton]) at **0.50 USD/hour**. Replace with the real quote before running.

| id | memory arithmetic | time arithmetic | cost |
|---|---|---|---|
| `kern-roofline-apple-gemm` | largest GEMM: 3 × 8192² × 4 B = 0.8 GB; largest elementwise: 3 inputs + 1 output × 1 GB = 4 GB → 4.0 GB | 3 backends × 10 size points × 20 repetitions × ≤ 2 s = 1200 s ≈ 0.3 h | 0 |
| `kern-mlx-fused-softmax` | 8192² × 4 B = 0.27 GB per array; unfused chain holds up to 5 such arrays ≈ 1.3 GB → 2.0 GB | 3 variants × 50 calls × < 1 s, plus shader compilation → 0.2 h | 0 |
| `kern-tiled-attention-memory` | naive at N = 32768: S and P are 32768² × 4 B = 4.29 GB each, plus one softmax temporary ≈ 12.9 GB → 16.0 GB; tiled: 1024 × 32768 × 4 B = 0.13 GB per block matrix, about 0.4 GB with temporaries | 4 sequence lengths × 2 variants × a few repetitions; FLOPs are negligible (4 × N² × d ≈ 2.7e11 at the largest size), time is memory traffic → 0.2 h | 0 |
| `kern-paged-kv-allocator` | bookkeeping only, no tensors → 0.5 GB | 100000 requests × mean 256 tokens = 2.56e7 simulated token slots, 8 allocator settings, pure Python → about 3 min = 0.05 h | 0 |
| `kern-triton-matmul-autotune` | 3 × 4096² × 2 B (FP16) = 0.1 GB → 1.0 GB of GPU memory | about 45 min environment setup + about 30 square sizes × about 10 autotune configurations × about 3 s compile-and-time ≈ 15 min + margin → 2.0 h rented | 2.0 h × 0.50 = 1.00 USD |
| `kern-triton-attention-vs-flash` | naive S at batch 2, 8 heads, N = 16384, FP16: 2 × 8 × 16384² × 2 B = 8.6 GB, same again for P = 17.2 GB (fits 24 GB); at N = 32768 each is 34 GB (out of memory, as the hypothesis predicts) → 24.0 GB | about 1.5 h setup including the flash-attn build, 6 lengths × 2 masks × 4 implementations of short runs, plus margin → 3.0 h rented | 3.0 h × 0.50 = 1.50 USD |

Total for the backlog: 0 USD on tier 0, about 2.50 USD on tier 1 under the stated rate assumption. The setup
times are guesses; the first run should record the real ones.

What this budget does not buy: anything on Hopper or Blackwell. Reproducing a FlashAttention-3 or -4 figure needs
an H100 or B200 [@flash-attention], and any tensor-, pipeline- or expert-parallel measurement needs several GPUs
with a fast interconnect; the published results used 8-GPU A100 servers with NVLink and InfiniBand
[@narayanan2021efficient]. Those are tier 2–3 and are deliberately not in this backlog.
