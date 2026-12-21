# Compute tiers

<!-- doc-covers: src/llmlab/run.py, src/llmlab/gpu_queue.py -->
<!-- doc-verified: 2cbed5c -->

Every experiment declares a tier. Agents execute tier 0 only. For tier 1–3, `llmlab run` writes a launch
manifest under `.runs/<experiment>/` and exits; a human launches it and owns the budget.

| tier | hardware | who launches | status |
|---|---|---|---|
| 0 | this machine: Apple M5 Max, 64 GB unified memory, 40-core GPU, PyTorch 2.11 on MPS | agent, through the queue | in use |
| 1 | one rented NVIDIA GPU | human | not set up |
| 2 | several GPUs on one node | human | not set up |
| 3 | multi-node cloud | human | not set up |

The research brief assumed an M5 Pro with 48 GB. Tier 0 is sized on the machine actually present.

## What is measured

From `experiments/core-throughput-ladder/results.json`: decoder-only GPT, context 256, batch 64, float32,
MPS, one execution per size, 40 timed steps each.

| parameters | width x layers | steady tokens/s | tokens per hour | driver memory after the run |
|---|---|---|---|---|
| 854,272 | 128 x 4 | 491,408 | 1.77e9 | 2.1 GiB |
| 4,856,320 | 256 x 6 | 172,404 | 6.2e8 | 3.2 GiB |
| 25,445,376 | 512 x 8 | 57,293 | 2.1e8 | 9.4 GiB |
| 85,366,272 | 768 x 12 | 17,883 | 6.4e7 | 15.8 GiB |

Rule read off the table: `tokens/s ~ 1.5e12 / parameters` from 25M parameters up. Below that, a model is
slower than the rule: by 2x at 4.9M, by 3.6x at 0.85M. Do not extrapolate above 85M from two points.

Run-to-run noise at the smallest size is in `experiments/core-noise-floor/`.

## What is not measured yet

- Anything above 85M parameters, any other context length or batch size. Memory grows with batch x context
  x width x layers; the table gives one point per size.
- Peak memory: the figure above is what the Metal driver holds after the run, caches included.
- Whether `torch.compile`, mixed precision or MLX change the picture on this machine.
- Any tier 1–3 figure. No hourly price is recorded here: prices move, and an agent must not size a paid run
  from a number it remembers. Whoever launches a paid run records the price they were quoted in the
  experiment's README.

## Writing an envelope

An experiment README states parameters, tokens, memory, wall clock and cost. For tier 0:

1. tokens = `max_steps × batch_size × context_length`; the config is rejected if this exceeds `max_tokens`.
2. wall clock = tokens ÷ the throughput of the closest row of the table above, naming the row. A sweep
   multiplies by its number of runs. If no row is close, say so and set `max_wall_seconds` as a guess to be
   corrected by the run.
   `scripts/backlog-envelopes` applies this to every backlog entry and flags those off by more than 2x.
3. A run that exceeds `max_wall_seconds` fails and writes no result. Raise the bound only with the measured
   throughput that justifies it.
4. The table is for a quiet machine. Eight busy CPU processes cost 15 % of throughput
   (`experiments/core-load-order-replication/`); the CPU pilots of three authoring agents cost half, and a
   36-run script bounded at 1.67 times its quiet estimate was stopped with nothing written. When other
   agents may be working, bound a script at 2.5 times the quiet estimate. The loss does not move under
   CPU load; latencies do.

## Queue

One accelerator run at a time across all worktrees. `uv run llmlab queue status` prints `idle` or the holder.
A run waits at most 45 minutes, then exits with `queue timeout`; report blocked. The slot is a kernel lock:
if the holder dies, it is released.

## What small scale shows

Tier 0 demonstrates mechanisms: that an implementation is correct, that one change beats another at a fixed
small budget, the shape of a curve over two or three orders of magnitude. It does not reproduce frontier
performance, and a ranking of methods at 1–100 M parameters can invert at larger scale. Each experiment's
`## Does not show` section says which of its conclusions are scale-bound.
